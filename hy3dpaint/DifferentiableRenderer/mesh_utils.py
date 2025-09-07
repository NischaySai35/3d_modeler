"""
mesh_utils_no_bpy.py
A replacement for your bpy-based mesh_utils.py that:
 - saves OBJ+MTL and texture maps
 - converts OBJ -> GLB using trimesh
 - works without Blender (no bpy)

Dependencies: trimesh, Pillow, numpy
"""

import os
from io import StringIO
from typing import Optional, Dict, Any, Tuple

import numpy as np
from PIL import Image
import trimesh


def _safe_to_numpy(arr, dtype=np.float32):
    if arr is None:
        return None
    return np.asarray(arr, dtype=dtype)


def _get_base_path_and_name(mesh_path: str) -> Tuple[str, str]:
    base_path = os.path.splitext(mesh_path)[0]
    name = os.path.basename(base_path)
    return base_path, name


def _save_image_from_array(img_arr: np.ndarray, out_path: str, as_bgr=False) -> str:
    """
    img_arr expected either:
      - float in [0,1] (H,W,3) or (H,W)
      - uint8 in 0..255
    Returns basename of saved file.
    """
    if img_arr is None:
        return None

    arr = np.asarray(img_arr)
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)

    # If single channel -> convert to RGB using L mode then convert to RGB
    if arr.ndim == 2:
        pil = Image.fromarray(arr, mode='L')
    elif arr.ndim == 3 and arr.shape[2] == 3:
        # PIL expects RGB order
        pil = Image.fromarray(arr.astype(np.uint8), mode='RGB')
    elif arr.ndim == 3 and arr.shape[2] == 4:
        pil = Image.fromarray(arr.astype(np.uint8), mode='RGBA')
    else:
        raise ValueError("Unsupported image array shape: {}".format(arr.shape))

    pil.save(out_path)
    return os.path.basename(out_path)


def _write_mtl(f, texture_maps: Dict[str, str], is_pbr: bool):
    """
    Write a simple MTL file. Accepts keys in texture_maps:
      - 'diffuse', 'metallic', 'roughness', 'normal'
    """
    f.write("newmtl Material\n")
    if is_pbr:
        # a minimal PBR-like mapping (many viewers ignore custom map_P* keys,
        # but map_Kd (diffuse) and bump/normal are common)
        props = {
            "Kd": "0.800 0.800 0.800",
            "Ke": "0.000 0.000 0.000",
            "Ni": "1.500",
            "d": "1.0",
            "illum": "2",
        }
        for k, v in props.items():
            f.write(f"{k} {v}\n")
        if "diffuse" in texture_maps:
            f.write(f"map_Kd {texture_maps['diffuse']}\n")
        if "metallic" in texture_maps:
            # some viewers don't read custom names; write as map_Ks fallback
            f.write(f"map_Ks {texture_maps['metallic']}\n")
        if "roughness" in texture_maps:
            f.write(f"# roughness map saved as {texture_maps['roughness']}\n")
        if "normal" in texture_maps:
            f.write(f"map_Bump {texture_maps['normal']}\n")
    else:
        props = {
            "Ns": "250.000000",
            "Ka": "0.200 0.200 0.200",
            "Kd": "0.800 0.800 0.800",
            "Ks": "0.500 0.500 0.500",
            "Ke": "0.000 0.000 0.000",
            "Ni": "1.500",
            "d": "1.0",
            "illum": "3",
        }
        for k, v in props.items():
            f.write(f"{k} {v}\n")
        if "diffuse" in texture_maps:
            f.write(f"map_Kd {texture_maps['diffuse']}\n")


def _create_obj_text(vtx_pos: np.ndarray, vtx_uv: Optional[np.ndarray], pos_idx: np.ndarray, uv_idx: Optional[np.ndarray], name: str) -> str:
    """
    Create OBJ content string.
    vtx_pos: (N,3)
    vtx_uv: (M,2) or None
    pos_idx: (F, K) face indices (0-based) -- K usually 3 (triangles) or 4 (quads)
    uv_idx: same shape as pos_idx mapping into vtx_uv (0-based) or None
    """
    buf = StringIO()
    buf.write(f"mtllib {name}.mtl\n")
    buf.write(f"o {name}\n")

    # write vertices
    for v in vtx_pos:
        buf.write("v {:.6f} {:.6f} {:.6f}\n".format(float(v[0]), float(v[1]), float(v[2])))

    # write uvs if present
    if vtx_uv is not None:
        for uv in vtx_uv:
            buf.write("vt {:.6f} {:.6f}\n".format(float(uv[0]), float(uv[1])))

    buf.write("s 0\nusemtl Material\n")

    # faces: OBJ indices are 1-based. If uv present, write v/vt else v
    for face_idx_row in pos_idx:
        face_entries = []
        for i, vid in enumerate(face_idx_row):
            v1 = int(vid) + 1
            if (uv_idx is not None) and (vtx_uv is not None):
                uv_id = int(uv_idx.reshape(pos_idx.shape)[0] if False else uv_idx)  # placeholder (we'll handle normal case below)
                # Actually uv_idx shape should match pos_idx. We'll assume uv_idx provided similarly.
            if uv_idx is not None and vtx_uv is not None:
                uv_val = int(uv_idx[face_idx_row.tolist().index(vid)][0]) if False else None
            # Simpler approach: treat uv_idx as an array with same shape as pos_idx
        # Instead of above complicated logic, rebuild faces using vectorized approach below.

    # Clean approach: handle pos_idx and uv_idx array shapes
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    if uv_idx is not None and vtx_uv is not None:
        uv_idx = np.asarray(uv_idx, dtype=np.int64)
        for f_row, uv_row in zip(pos_idx, uv_idx):
            entries = []
            for vi, uvi in zip(f_row, uv_row):
                entries.append(f"{int(vi)+1}/{int(uvi)+1}")
            buf.write("f " + " ".join(entries) + "\n")
    else:
        for f_row in pos_idx:
            entries = [str(int(vi)+1) for vi in f_row]
            buf.write("f " + " ".join(entries) + "\n")

    return buf.getvalue()


def save_obj_mesh(
    mesh_path: str,
    vtx_pos,
    pos_idx,
    vtx_uv=None,
    uv_idx=None,
    texture: Optional[np.ndarray] = None,
    metallic: Optional[np.ndarray] = None,
    roughness: Optional[np.ndarray] = None,
    normal: Optional[np.ndarray] = None,
):
    """
    Save mesh to OBJ + MTL + texture files.
    Inputs accept lists/numpy arrays similar to previous file.
    """
    vtx_pos = _safe_to_numpy(vtx_pos, dtype=np.float32)
    pos_idx = np.asarray(pos_idx, dtype=np.int64)
    vtx_uv = _safe_to_numpy(vtx_uv, dtype=np.float32) if vtx_uv is not None else None
    uv_idx = np.asarray(uv_idx, dtype=np.int64) if uv_idx is not None else None

    base_path, name = _get_base_path_and_name(mesh_path)
    # Ensure folder exists
    os.makedirs(os.path.dirname(mesh_path) or ".", exist_ok=True)

    # Write OBJ
    obj_text = _create_obj_text(vtx_pos, vtx_uv, pos_idx, uv_idx, name)
    with open(mesh_path, "w") as f:
        f.write(obj_text)

    # Save textures to files (basename only stored in mtl)
    texture_maps = {}
    if texture is not None:
        diffuse_name = f"{name}_diffuse.png"
        texture_maps["diffuse"] = _save_image_from_array(texture, base_path + "_diffuse.png")
    if metallic is not None:
        texture_maps["metallic"] = _save_image_from_array(metallic, base_path + "_metallic.png")
    if roughness is not None:
        texture_maps["roughness"] = _save_image_from_array(roughness, base_path + "_roughness.png")
    if normal is not None:
        texture_maps["normal"] = _save_image_from_array(normal, base_path + "_normal.png")

    # Write MTL
    mtl_path = base_path + ".mtl"
    with open(mtl_path, "w") as f:
        _write_mtl(f, texture_maps, is_pbr=("metallic" in texture_maps or "roughness" in texture_maps))

    return True


def save_mesh(*args, **kwargs):
    """Compat wrapper with previous name."""
    return save_obj_mesh(*args, **kwargs)


def convert_obj_to_glb(
    obj_path: str,
    glb_path: str,
    shade_type: str = "SMOOTH",
    auto_smooth_angle: float = 60,
    merge_vertices: bool = False,
) -> bool:
    """
    Convert OBJ -> GLB without Blender using trimesh.
    - loads the obj (and referenced textures if present)
    - optionally merge vertices
    - exports a binary GLB file
    """
    try:
        # Use scene=True so that multiple meshes + materials / textures are preserved
        scene_or_mesh = trimesh.load(obj_path, force=None, skip_materials=False)
        # trimesh.load can return a Trimesh or a Scene
        if isinstance(scene_or_mesh, trimesh.Trimesh):
            mesh_obj = scene_or_mesh
            scene = trimesh.Scene(mesh_obj)
        else:
            scene = scene_or_mesh

        # merge vertices if requested (apply to all geometry)
        if merge_vertices:
            for name, geom in list(scene.geometry.items()):
                geom.merge_vertices()

        # export as glb (bytes)
        exported = scene.export(file_type="glb")
        # exported may be bytes or a string -> ensure bytes
        if isinstance(exported, str):
            exported = exported.encode("utf-8")
        with open(glb_path, "wb") as f:
            f.write(exported)
        return True
    except Exception as e:
        print("convert_obj_to_glb error:", e)
        return False
