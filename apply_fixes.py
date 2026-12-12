"""
ARCHA colour fix patcher
------------------------
Run this once, in the same folder as your app.py:

    python apply_fixes.py

It makes a backup (app_backup_before_color_fix.py), then edits ONLY the
OpenMVS / textured-model parts of app.py. Your design is not touched.
If any part of your file does not match, nothing is changed.
"""

import py_compile
import re
import shutil
import sys
import tempfile
from pathlib import Path

target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("app.py")

if not target.exists():
    sys.exit(f"Could not find {target}. Put apply_fixes.py in the same folder as app.py.")

src = target.read_text(encoding="utf-8")

if "def fix_glb_materials" in src:
    sys.exit("This app.py already has the colour fix. Nothing to do.")


# ---------------------------------------------------------------
# 1. constant
# ---------------------------------------------------------------

CONSTANT_ANCHOR = "    colmap = str(COLMAP_EXE)\n"

CONSTANT_BLOCK = '''
# Colour for mesh faces that no photograph can see (stone tone instead of
# OpenMVS's default orange).  0x9A8D70 = 10128752
EMPTY_FACE_COLOR = "10128752"
'''


# ---------------------------------------------------------------
# 2. new helper functions (inserted before get_openmvs_result)
# ---------------------------------------------------------------

NEW_HELPERS = r'''def get_process_env():
    env = os.environ.copy()

    if QT_PLUGINS.exists():
        env["QT_PLUGIN_PATH"] = str(QT_PLUGINS)

    if QT_PLATFORMS.exists():
        env["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(QT_PLATFORMS)

    return env


def choose_resolution_level(image_folder):
    """
    Small images (for example 512 px renders) must be processed at full
    resolution. Large photographs can be halved to save time.
    """
    try:
        for path in sorted(Path(image_folder).glob("*")):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue

            image = cv2.imread(str(path))

            if image is not None:
                return 0 if max(image.shape[:2]) <= 1000 else 1
    except Exception:
        pass

    return 1


def run_texture_to_glb(dense_scene, mesh_path, glb_path, cwd, env=None):
    """
    Texture the mesh and export a GLB with the photo texture embedded.
    First try with a neutral colour for unseen faces; if this OpenMVS
    version does not know that option, retry without it.
    """
    texture_exe = OPENMVS_BIN / "TextureMesh.exe"

    if not texture_exe.exists():
        raise FileNotFoundError("OpenMVS TextureMesh tool was not found.")

    base_command = [
        texture_exe,
        dense_scene,
        "-m", mesh_path,
        "-o", glb_path,
        "--export-type", "glb",
        "--global-seam-leveling", "0",
        "--local-seam-leveling", "0"
    ]

    try:
        run_command(
            base_command + ["--empty-color", EMPTY_FACE_COLOR],
            "Texture mapping and GLB export",
            cwd=cwd,
            env=env
        )
    except RuntimeError:
        run_command(
            base_command,
            "Texture mapping and GLB export",
            cwd=cwd,
            env=env
        )

    glb_path = Path(glb_path)

    if not glb_path.exists() or glb_path.stat().st_size < 1000:
        raise RuntimeError("The textured 3D model could not be exported.")

    embed_glb_image_textures(glb_path)

    if not glb_has_embedded_basecolor_texture(glb_path):
        raise RuntimeError(
            "OpenMVS exported geometry without an embedded photo texture. "
            "Verify that the undistorted photographs are available to "
            "scene_dense.mvs, then repeat the texture stage."
        )

    return glb_path


def run_openmvs_dense_stages(output_dir, env, resolution_level):
    """
    Dense point cloud -> mesh -> refined mesh -> textured GLB.
    Starts from an existing scene.mvs (the COLMAP import).
    """
    output_dir = Path(output_dir)
    scene_file = output_dir / "scene.mvs"

    if not scene_file.exists():
        raise FileNotFoundError(
            "scene.mvs was not found, so this model cannot be rebuilt."
        )

    densify = OPENMVS_BIN / "DensifyPointCloud.exe"
    reconstruct = OPENMVS_BIN / "ReconstructMesh.exe"
    refine = OPENMVS_BIN / "RefineMesh.exe"

    for tool in (densify, reconstruct, refine):
        if not tool.exists():
            raise FileNotFoundError(f"{tool.name} was not found.")

    dense_scene = output_dir / "scene_dense.mvs"
    dense_cloud = output_dir / "scene_dense.ply"
    mesh_scene = output_dir / "scene_dense_mesh.mvs"
    mesh_file = output_dir / "scene_dense_mesh.ply"
    refined_scene = output_dir / "scene_dense_mesh_refined.mvs"
    refined_mesh = output_dir / "scene_dense_mesh_refined.ply"
    glb_path = output_dir / "artifact_textured.glb"

    run_command([
        densify,
        scene_file,
        "--resolution-level", str(resolution_level),
        "--number-views", "6",
        "--max-threads", "0"
    ], "Dense reconstruction", cwd=output_dir, env=env)

    run_command([
        reconstruct,
        dense_scene,
        "-p", dense_cloud,
        "-o", mesh_scene
    ], "Mesh reconstruction", cwd=output_dir, env=env)

    run_command([
        refine,
        dense_scene,
        "-m", mesh_file,
        "-o", refined_scene,
        "--scales", "1",
        "--max-face-area", "16"
    ], "Mesh refinement", cwd=output_dir, env=env)

    return run_texture_to_glb(
        dense_scene,
        refined_mesh,
        glb_path,
        cwd=output_dir,
        env=env
    )


def list_saved_openmvs_folders():
    """Saved OpenMVS reconstructions that can be rebuilt, newest first."""
    folders = [
        folder for folder in OUTPUT_DIR.glob("openmvs_*")
        if folder.is_dir() and (folder / "scene.mvs").exists()
    ]

    return sorted(
        folders,
        key=lambda folder: folder.stat().st_mtime,
        reverse=True
    )


def fix_glb_materials(glb_path):
    """
    Some exporters leave the glTF material fully metallic, which makes a
    photo-textured object render black. Rewrite it as a matte, double-sided
    surface. Returns the fixed copy (or the original if anything fails).
    """
    glb_path = Path(glb_path)
    fixed_path = glb_path.with_name(glb_path.stem + "_fixed.glb")

    if (
        fixed_path.exists()
        and fixed_path.stat().st_size > 1000
        and fixed_path.stat().st_mtime >= glb_path.stat().st_mtime
    ):
        return fixed_path

    try:
        scene = trimesh.load(str(glb_path), force="scene", process=False)

        for geometry in scene.geometry.values():
            visual = getattr(geometry, "visual", None)
            material = getattr(visual, "material", None)

            if material is None:
                continue

            if hasattr(material, "metallicFactor"):
                material.metallicFactor = 0.0
                material.roughnessFactor = 0.9
                material.doubleSided = True

            else:
                image = getattr(material, "image", None)

                if image is not None:
                    visual.material = trimesh.visual.material.PBRMaterial(
                        baseColorTexture=image,
                        metallicFactor=0.0,
                        roughnessFactor=0.9,
                        doubleSided=True
                    )

        scene.export(str(fixed_path))

        if fixed_path.exists() and fixed_path.stat().st_size > 1000:
            return fixed_path

    except Exception:
        pass

    return glb_path


def get_texture_images(glb_path):
    """Return the photo texture image(s) stored inside the GLB."""
    images = []

    try:
        scene = trimesh.load(str(glb_path), force="scene", process=False)

        for geometry in scene.geometry.values():
            visual = getattr(geometry, "visual", None)
            material = getattr(visual, "material", None)

            if material is None:
                continue

            image = getattr(material, "baseColorTexture", None)

            if image is None:
                image = getattr(material, "image", None)

            if image is not None:
                images.append(image)

    except Exception:
        pass

    return images


'''

HELPERS_ANCHOR = "def get_openmvs_result(folder):"


# ---------------------------------------------------------------
# 3. replacement functions (swapped in by name)
# ---------------------------------------------------------------

REPLACE_COMPLETE = r'''def complete_existing_openmvs_reconstruction(output_dir, resolution_level=None):
    """Resume only missing OpenMVS stages in an existing reconstruction folder."""
    output_dir = Path(output_dir)
    tools = {
        "DensifyPointCloud": OPENMVS_BIN / "DensifyPointCloud.exe",
        "ReconstructMesh": OPENMVS_BIN / "ReconstructMesh.exe",
        "RefineMesh": OPENMVS_BIN / "RefineMesh.exe",
    }
    for name, executable in tools.items():
        if not executable.exists():
            raise FileNotFoundError(f"OpenMVS {name}.exe was not found.")

    scene_file = output_dir / "scene.mvs"
    dense_scene = output_dir / "scene_dense.mvs"
    dense_cloud = output_dir / "scene_dense.ply"
    mesh_scene = output_dir / "scene_dense_mesh.mvs"
    mesh_file = output_dir / "scene_dense_mesh.ply"
    refined_scene = output_dir / "scene_dense_mesh_refined.mvs"
    refined_mesh = output_dir / "scene_dense_mesh_refined.ply"

    process_env = get_process_env()

    if resolution_level is None:
        resolution_level = choose_resolution_level(output_dir / "dense" / "images")

    # Resume from the earliest missing stage; keep all valid existing outputs.
    if not dense_scene.exists() or not dense_cloud.exists():
        if not scene_file.exists():
            raise FileNotFoundError(
                "The OpenMVS scene.mvs file is missing. Re-run the dense reconstruction stage from the Reconstruction Studio."
            )
        run_command([
            tools["DensifyPointCloud"], scene_file,
            "--resolution-level", str(resolution_level),
            "--number-views", "6", "--max-threads", "0"
        ], "Resuming dense point-cloud reconstruction", cwd=output_dir, env=process_env)

    if not dense_scene.exists() or not dense_cloud.exists():
        raise RuntimeError("OpenMVS did not produce both scene_dense.mvs and scene_dense.ply.")

    if not mesh_file.exists():
        run_command([
            tools["ReconstructMesh"], dense_scene,
            "-p", dense_cloud, "-o", mesh_scene
        ], "Resuming OpenMVS mesh reconstruction", cwd=output_dir, env=process_env)

    if not mesh_file.exists():
        raise RuntimeError("OpenMVS mesh reconstruction did not create scene_dense_mesh.ply.")

    if not refined_mesh.exists():
        run_command([
            tools["RefineMesh"], dense_scene,
            "-m", mesh_file, "-o", refined_scene,
            "--scales", "1", "--max-face-area", "16"
        ], "Resuming OpenMVS mesh refinement", cwd=output_dir, env=process_env)

    if not refined_mesh.exists() or refined_mesh.stat().st_size < 100:
        raise RuntimeError("OpenMVS mesh refinement did not create a usable refined mesh.")

    return refined_mesh


'''

REPLACE_EXPORT = r'''def export_glb_from_existing_openmvs(output_dir):
    """Export GLB from an existing refined OpenMVS mesh."""

    output_dir = Path(output_dir)

    dense_scene = output_dir / "scene_dense.mvs"
    refined_mesh = output_dir / "scene_dense_mesh_refined.ply"
    glb_path = output_dir / "artifact_textured.glb"

    # Resume any missing OpenMVS stages instead of failing on a partial run.
    complete_existing_openmvs_reconstruction(output_dir)

    return run_texture_to_glb(
        dense_scene,
        refined_mesh,
        glb_path,
        cwd=output_dir,
        env=get_process_env()
    )


'''

REPLACE_PIPELINE = r'''def run_openmvs_pipeline(image_folder, model_folder, reconstruction_id):
    image_folder = Path(image_folder)
    model_folder = Path(model_folder)

    output_dir = OUTPUT_DIR / f"openmvs_{reconstruction_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    dense_dir = output_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    interface_tool = OPENMVS_BIN / "InterfaceCOLMAP.exe"

    if not image_folder.exists() or not model_folder.exists():
        raise FileNotFoundError("Required image or COLMAP folder is missing.")

    if not COLMAP_EXE.exists():
        raise FileNotFoundError("COLMAP executable was not found.")

    if not interface_tool.exists():
        raise FileNotFoundError("InterfaceCOLMAP was not found in the OpenMVS installation.")

    process_env = get_process_env()

    run_command([
        COLMAP_EXE, "image_undistorter",
        "--image_path", image_folder,
        "--input_path", model_folder,
        "--output_path", dense_dir,
        "--output_type", "COLMAP"
    ], "COLMAP image undistortion", cwd=output_dir, env=process_env)

    scene_file = output_dir / "scene.mvs"

    run_command([
        interface_tool,
        "-i", dense_dir,
        "-o", scene_file,
        "--image-folder", dense_dir / "images"
    ], "OpenMVS import", cwd=output_dir, env=process_env)

    glb_path = run_openmvs_dense_stages(
        output_dir,
        process_env,
        choose_resolution_level(image_folder)
    )

    return {
        "output_dir": str(output_dir),
        "dense_cloud": str(output_dir / "scene_dense.ply"),
        "mesh": str(output_dir / "scene_dense_mesh_refined.ply"),
        "textured_scene": str(glb_path),
        "glb_path": str(glb_path)
    }


'''

REPLACE_VIEWER = r'''def render_glb_viewer(glb_path):
    glb_path = Path(glb_path)

    if not glb_path.exists():
        st.error("The textured 3D model could not be found.")
        return

    raw_glb = glb_path.read_bytes()
    if len(raw_glb) < 1000 or raw_glb[:4] != b"glTF":
        st.error("The saved model is not a valid GLB file. Run texture mapping again for this reconstruction.")
        return

    # Confirm that trimesh can parse the exported GLB before embedding it.
    try:
        _check_scene = trimesh.load(str(glb_path), force="scene", process=False)
        if not isinstance(_check_scene, trimesh.Scene) or not _check_scene.geometry:
            st.error("The GLB file contains no readable 3D geometry.")
            return
        _has_embedded_texture = glb_has_embedded_basecolor_texture(glb_path)
        if not _has_embedded_texture:
            st.error(
                "This GLB has geometry but no embedded photo texture. The white appearance is not a viewer colour setting; "
                "the OpenMVS texture atlas was not included. Return to Dense Reconstruction and regenerate the photo texture."
            )
            return
    except Exception as _glb_error:
        st.error(f"The GLB model could not be parsed: {_glb_error}")
        return

    # Show a matte, double-sided copy so the photo texture is not rendered black.
    display_path = fix_glb_materials(glb_path)
    encoded = base64.b64encode(display_path.read_bytes()).decode("ascii")

    html = f"""
    <script type="module"
      src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js">
    </script>

    <style>
      html,body {{
        margin:0;
        padding:0;
        background:#17231f;
      }}

      model-viewer {{
        width:100%;
        height: min(72vh, 760px);
        min-height:520px;
        background:radial-gradient(ellipse at 50% 35%,#343a31 0%,#1b211d 58%,#111614 100%);
        --poster-color:#171d19;
        --progress-bar-color:#c5a16a;
        --progress-mask:#1a211d;
        outline:none;
      }}

      .hint {{
        font:12px Arial,sans-serif;
        color:#e5c59e;
        text-align:center;
        padding:8px;
      }}
    </style>

    <model-viewer
      src="data:model/gltf-binary;base64,{encoded}"
      camera-controls
      touch-action="pan-y"
      auto-rotate
      rotation-per-second="12deg"
      shadow-intensity="0.8"
      exposure="1.15"
      environment-image="neutral"
      tone-mapping="neutral"
      shadow-softness="0.75"
      camera-orbit="0deg 75deg auto"
      min-camera-orbit="auto 10deg auto"
      max-camera-orbit="auto 170deg auto"
      interaction-prompt="auto"
      loading="eager"
      reveal="auto"
      alt="Interactive textured archaeological artifact">
      <div slot="progress-bar" class="progress-bar"><div class="update-bar"></div></div>
    </model-viewer>

    <script>
      // Keep the photograph texture matte, without an extra material tint.
      const archaViewer = document.querySelector('model-viewer');
      archaViewer.addEventListener('load', () => {{
        try {{
          const materials = archaViewer.model.materials || [];
          for (const material of materials) {{
            const pbr = material.pbrMetallicRoughness;
            if (pbr) {{
              pbr.setBaseColorFactor([1, 1, 1, 1]);
              pbr.setMetallicFactor(0.0);
              pbr.setRoughnessFactor(0.9);
            }}
          }}
        }} catch (error) {{
          console.warn('ARCHA material display adjustment:', error);
        }}
      }});
    </script>

    <div class="hint">
      Drag to rotate · Scroll or pinch to zoom · Touch to inspect
    </div>
    """

    components.html(html, height=720, scrolling=False)


'''

FUNCTION_REPLACEMENTS = {
    "complete_existing_openmvs_reconstruction": REPLACE_COMPLETE,
    "export_glb_from_existing_openmvs": REPLACE_EXPORT,
    "run_openmvs_pipeline": REPLACE_PIPELINE,
    "render_glb_viewer": REPLACE_VIEWER,
}


# ---------------------------------------------------------------
# 4. interface additions
# ---------------------------------------------------------------

VIEWER_ANCHOR = (
    "            render_glb_viewer(glb_path)\n"
    "\n"
    '            render_measurement_panel(glb_path, key_suffix="textured")\n'
)

VIEWER_REPLACEMENT = r'''            render_glb_viewer(glb_path)

            with st.expander("Texture map used by the model (diagnostic)"):
                atlas_images = get_texture_images(glb_path)

                if atlas_images:
                    for atlas_index, atlas in enumerate(atlas_images):
                        try:
                            preview = atlas.convert("RGB")
                            original_size = preview.size
                            preview.thumbnail((1024, 1024))

                            st.image(
                                preview,
                                caption=(
                                    f"Texture atlas {atlas_index + 1} "
                                    f"({original_size[0]} x {original_size[1]} px)"
                                ),
                                use_container_width=True
                            )
                        except Exception:
                            st.info("A texture image was found but could not be previewed.")
                else:
                    st.info("No texture image was found inside the model.")

            render_measurement_panel(glb_path, key_suffix="textured")
'''

REBUILD_ANCHOR = "\n    with inspect_tab:\n"

REBUILD_BLOCK = r'''
        # ---- Rebuild a saved reconstruction at higher quality ----
        st.divider()

        with st.expander("Rebuild a saved reconstruction at higher quality (advanced)"):

            saved_folders = list_saved_openmvs_folders()

            if not saved_folders:
                st.info("No saved OpenMVS reconstruction was found in the outputs folder.")

            else:
                st.caption(
                    "Runs dense reconstruction, mesh refinement and photo texturing "
                    "again with improved settings, using a reconstruction that was "
                    "already saved. You do not need to upload photographs or run "
                    "COLMAP again. This takes several minutes."
                )

                chosen_name = st.selectbox(
                    "Saved reconstruction (newest first)",
                    [folder.name for folder in saved_folders],
                    key="rebuild_folder_choice"
                )

                rebuild_quality = st.selectbox(
                    "Rebuild quality",
                    [
                        "Full resolution (best quality)",
                        "Half resolution (faster)"
                    ],
                    key="rebuild_quality_choice"
                )

                if st.button("Rebuild Textured 3D Model", key="rebuild_model_button"):

                    chosen_folder = OUTPUT_DIR / chosen_name

                    try:
                        with st.spinner(
                            "Rebuilding the textured model. Please keep this window open..."
                        ):
                            rebuilt_glb = run_openmvs_dense_stages(
                                chosen_folder,
                                get_process_env(),
                                0 if rebuild_quality.startswith("Full") else 1
                            )

                        st.session_state["openmvs_result"] = get_openmvs_result(
                            chosen_folder
                        )
                        st.session_state["glb_path"] = str(rebuilt_glb)

                        st.success(
                            "The textured model was rebuilt. Open the 3D Artifact Viewer workspace to see it."
                        )

                    except Exception as rebuild_error:
                        st.error("Rebuild failed.")
                        st.code(str(rebuild_error))

    with inspect_tab:
'''


# ---------------------------------------------------------------
# apply
# ---------------------------------------------------------------

problems = []


def need_once(text, anchor, label):
    count = text.count(anchor)
    if count != 1:
        problems.append(f"{label}: expected 1 match, found {count}")
    return count == 1


need_once(src, CONSTANT_ANCHOR, "colmap detection line")
need_once(src, HELPERS_ANCHOR, "get_openmvs_result definition")
need_once(src, VIEWER_ANCHOR, "3D viewer call")
need_once(src, REBUILD_ANCHOR, "inspect tab start")

patterns = {}

for name in FUNCTION_REPLACEMENTS:
    pattern = re.compile(rf"^def {name}\(.*?(?=^def )", re.M | re.S)
    patterns[name] = pattern
    found = len(pattern.findall(src))
    if found != 1:
        problems.append(f"function {name}: expected 1 match, found {found}")

if problems:
    print("Nothing was changed, because your app.py differs from what this patcher expects:")
    for problem in problems:
        print("  -", problem)
    sys.exit(1)

patched = src

for name, replacement in FUNCTION_REPLACEMENTS.items():
    patched = patterns[name].sub(lambda match, text=replacement: text, patched, count=1)

patched = patched.replace(CONSTANT_ANCHOR, CONSTANT_ANCHOR + CONSTANT_BLOCK, 1)
patched = patched.replace(HELPERS_ANCHOR, NEW_HELPERS + HELPERS_ANCHOR, 1)
patched = patched.replace(VIEWER_ANCHOR, VIEWER_REPLACEMENT, 1)
patched = patched.replace(REBUILD_ANCHOR, REBUILD_BLOCK, 1)

# make sure the result is valid Python before touching the real file
with tempfile.TemporaryDirectory() as folder:
    test_file = Path(folder) / "app_test.py"
    test_file.write_text(patched, encoding="utf-8")

    try:
        py_compile.compile(str(test_file), doraise=True)
    except py_compile.PyCompileError as error:
        print("The patched file had a syntax problem, so nothing was changed.")
        print(error)
        sys.exit(1)

backup = target.with_name("app_backup_before_color_fix.py")
shutil.copyfile(target, backup)
target.write_text(patched, encoding="utf-8")

print("Done!")
print(f"  Backup of your old file: {backup.name}")
print(f"  Updated file:            {target.name}")
print("Now restart Streamlit:  streamlit run app.py")
