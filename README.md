# Repix

Repix is split into two deployable modules:

- `frontend/`: accessible React interface for uploading images and painting removal masks.
- `backend/`: FastAPI inpainting service exposing isotropic, anisotropic, and TV methods.

## Local development

Start the core:

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn app.main:app --app-dir backend --reload --port 8000
```

Start the frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Docker

```powershell
docker compose up --build
```

The frontend is available at `http://localhost:5173` and the API at `http://localhost:8000`.
