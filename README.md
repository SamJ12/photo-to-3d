# photo-to-3d

Upload a photo of a person → textured 3D model (Hunyuan3D-2.1) → rigged with a Mixamo skeleton (Make-It-Animatable).

- `inbox/` photos waiting to be processed (the web page uploads here)
- `status/` progress for each photo
- `results/<id>/` `rigged.glb`, `rigged.fbx`, `model.glb`

Runs on GitHub Actions using free Hugging Face GPUs. Needs the `HF_TOKEN` Actions secret.
