.venv/bin/airclay replay runs/demos/20261204-105438-gru-boost-1o3svbqb/camera.mp4

AIRCLAY_BLENDER=/Applications/Blender.app/Contents/MacOS/Blender bash scripts/start_blender.sh

.venv/bin/airclay track --backend rules --mirror --orbit-direction surface
.venv/bin/airclay track --backend gru-boost --checkpoint runs/received/issac_20261023/airclay-B-to-AE-20261023/evidence/b_v2_20261023/gru_seed42/best.pt --mirror --orbit-direction surface