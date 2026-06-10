# Poemscape

Poemscape is a poetry-learning application with a UniApp mini-program frontend,
a local Flask/MySQL backend, and an AutoDL-hosted student model service.

## Repository layout

- `前端代码/poem/`: UniApp mini-program source.
- `behind.py`: local Flask API and database integration.
- `student_model.py`: SSH tunnel and model API client.
- `model-service/`: AutoDL model service, training scripts, and documentation.
- `poemscape.sql`: MySQL schema and initial data.

Large model weights, datasets, indexes, checkpoints, and generated outputs are
intentionally excluded from GitHub. They remain under
`/root/autodl-tmp/project_root` on AutoDL.

## Local setup

1. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and fill in the AutoDL SSH and MySQL values.
   Never commit `.env`.

3. Import `poemscape.sql` into MySQL.

4. Start the remote model service and local backend:

   ```bash
   python start_system.py
   ```

5. Open `前端代码/poem/` with HBuilderX or the WeChat developer tools.

The startup script connects to AutoDL, runs the remote `start_model.sh`, and
then starts the local Flask backend. The backend creates an SSH tunnel to the
model service when the first model request arrives.

## AutoDL resources

The AutoDL instance must contain the excluded `models/` and `data/` directories
under `AUTODL_PROJECT_ROOT`. See `model-service/docs/` for training, evaluation,
and deployment notes.
