# Malaria Prediction System

A Flask application with account registration/login, a malaria-risk screening form, and a downloadable PDF summary.

## What was updated in this version

- Server-side username and password validation during registration.
- Confirm-password validation before an account is created.
- Clear success/error notifications for registration, sign-in, and sign-out.
- Show/hide controls for password fields on both account pages.
- A selected, compressed mosquito photograph on the home-page hero, with soft gradient blending along the image join and top edge.
- Updated sign-in, create-account, dashboard, and logout navigation styles.
- Safer session-cookie defaults and a deployment secret-key setting.

## Run locally

1. Create and activate a Python virtual environment.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Set a private session key (use a different, long random value for your own deployment):

   ```bash
   export SECRET_KEY="replace-this-with-a-long-random-secret"
   ```

4. Start the app:

   ```bash
   python app.py
   ```

5. Open `http://127.0.0.1:5000`.

## Prediction model files required

The trained model files are not included in this ZIP. To enable the prediction feature, place both files in the same folder as `app.py`:

- `malaria_model02.pkl`
- `scaler02.pkl`

These must be the exact model and scaler artifacts saved by the training notebook. The home, registration, and login pages can run without them, but prediction is intentionally disabled until both files are present.

## Deployment on Render

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`
- Add a stable, private `SECRET_KEY` environment variable in the service settings.
- Add the two trained `.pkl` files to the deployed application (or load them from secure persistent storage).
- SQLite is suitable for local testing. For a production service, use a managed database such as PostgreSQL or attach persistent storage; ordinary ephemeral application files can be lost during redeploys/restarts.

## Account validation

- Usernames must contain 3–20 letters, numbers, or underscores.
- Passwords must be at least 8 characters and include uppercase, lowercase, and a number.
- Registration checks the confirmation password on the server.
- Passwords are stored as hashes, not plain text.

## Important note

This application gives a machine-learning screening estimate. It is not a medical diagnosis and should not replace a malaria test or advice from a qualified health professional.
