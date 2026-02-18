# env
set -e
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118
cd 3rdparty/LLaVA-NeXT
pip install -e .
cd ..
cd lmms-eval
conda install -c conda-forge av pyarrow tiktoken -y
pip install -e .
cd ../..
pip uninstall numpy -y
pip install -r requirements.txt
pip install flash-attn --no-build-isolation