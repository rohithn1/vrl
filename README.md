CONDA_SUBDIR=osx-arm64 conda create -n sqbeta python=3.10
conda activate sqbeta
pip install -r backend/requirements.txt
python backend/wsgi.py

export VITE_API_BASE=http://127.0.0.1:5050/api
npm --prefix frontend install
npm --prefix frontend run dev

open http://127.0.0.1:5173