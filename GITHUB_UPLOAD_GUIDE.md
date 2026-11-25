# Publish TailGuard–BA–SVM on GitHub (beginner-friendly)

This ZIP is a ready-to-commit Git repository folder, but **it has not been uploaded to a GitHub account**. You control the repository's visibility and publication.

## Recommended: GitHub website + Git from your computer

1. Log in at https://github.com/ and click **New repository**.
2. Repository name: `tailguard-ba-svm`. Description: `Reproducible Pareto binary-bat optimization and nested validation on WDBC cytology features.` Choose **Private** initially while checking the manuscript results and licensing; switch to Public when ready.
3. Do not tick “Add README”, “Add .gitignore”, or “Choose a license”: these files are already in the project.
4. Extract `tailguard-ba-svm.zip` to a folder and open a terminal in that folder.
5. Check your installed Git (`git --version`). If needed, install it from https://git-scm.com/downloads.
6. Run these commands (replace **YOUR-USERNAME**):

```bash
git init
git branch -M main
git add .
git commit -m "Initial research implementation of TailGuard BA SVM"
git remote add origin https://github.com/YOUR-USERNAME/tailguard-ba-svm.git
git push -u origin main
```

**Authentication:** GitHub does not accept your account password for HTTPS Git operations. Use the secure sign-in prompt from Git Credential Manager or an appropriate personal access token; never paste credentials into the repository, screenshots, chat, or source files.

## Next updates

After you edit code or regenerate documentation:

```bash
git status
git add .
git commit -m "Improve experiments and manuscript alignment"
git push
```

The `results/` directory is intentionally `.gitignore`d. Do not try to publish unverified figures as if they reproduce the manuscript. To share verified results, consider a GitHub Release asset after running the full configuration.

## Verify the release

- The GitHub repository homepage should display `README.md`.
- Under **Actions**, the automated tests should pass.
- Confirm `LICENSE` and `CITATION.cff` meet your and your coauthor's requirements.
- Run `tailguard run --profile paper` and compare output metrics with the paper before making precise reproducibility claims.
- Add the actual GitHub URL to your manuscript's **Data and Code Availability** section only *after* publishing.

## Alternative without command line

On the new repository page, select **uploading an existing file** and drag the extracted files. For this multi-folder package, Git commands or GitHub Desktop are more reliable than browser upload. GitHub Desktop: https://desktop.github.com/.

## Suggested GitHub repository description

> TailGuard–BA–SVM: multi-objective tail-risk-aware sparse feature selection with binary bat optimization, calibrated SVMs, and nested evaluation on public WDBC cytology data.

## Suggested GitHub topics

`feature-selection`, `cvar`, `support-vector-machine`, `bat-algorithm`, `nested-cross-validation`, `breast-cancer`, `machine-learning`, `reproducibility`
