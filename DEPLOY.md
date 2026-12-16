# Putting GradLab online (free)

Streamlit Community Cloud runs Streamlit apps straight from a GitHub repo for free. GradLab only needs `streamlit`, `numpy` and `matplotlib`, all listed in `requirements.txt`.

## Steps

1. **Push the repo to GitHub.** If you're using Claude Code, ask it to push this folder to a public repo at `github.com/ps-devworks/gradlab`.
2. Go to **https://share.streamlit.io** and click **Continue with GitHub**. Allow Streamlit to see your repos.
3. Click **Create app**, then **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `ps-devworks/gradlab`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
   - **App URL:** pick a name, for example `gradlab`, giving `gradlab.streamlit.app` if it's free
5. Open **Advanced settings** and choose **Python 3.12**.
6. Click **Deploy**. The first build installs the packages and takes a few minutes. After that, every push to GitHub updates the app automatically.

## Good to know

- **Sleeping.** Free apps go to sleep after a while without visitors. The next visitor sees a "wake up" button, and the app is back in under a minute.
- **The theme** (light, ink on paper) comes from `.streamlit/config.toml` and is applied automatically.
- **If the build fails**, the log is on the app's page under **Manage app**. Copy the red error lines into Claude Code and ask it to fix them.
- **Your resume link** is the `.streamlit.app` URL. Put it in the repo's **About** box on GitHub too, so visitors can find the live app.
