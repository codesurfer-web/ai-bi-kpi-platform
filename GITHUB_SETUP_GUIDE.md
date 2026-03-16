# 🚀 GitHub Setup Guide — AI BI Platform

Complete step-by-step instructions to publish this project to your GitHub account.

---

## 📋 Prerequisites

- A [GitHub account](https://github.com) (free)
- [Git installed](https://git-scm.com/downloads) on your machine
- The project files downloaded to your computer

---

## STEP 1 — Install Git (if not already installed)

### Windows
1. Download from https://git-scm.com/download/windows
2. Run the installer (keep all default settings)
3. Open **Git Bash** from the Start menu

### macOS
```bash
# Option A — Homebrew (recommended)
brew install git

# Option B — Xcode Command Line Tools
xcode-select --install
```

### Linux (Ubuntu/Debian)
```bash
sudo apt update && sudo apt install git -y
```

**Verify installation:**
```bash
git --version
# Expected output: git version 2.x.x
```

---

## STEP 2 — Configure Git with Your Identity

Open Terminal (Mac/Linux) or Git Bash (Windows) and run:

```bash
git config --global user.name  "Your Full Name"
git config --global user.email "your-email@example.com"
```

> Use the same email address as your GitHub account.

---

## STEP 3 — Create a New Repository on GitHub

1. Go to **https://github.com** and sign in
2. Click the **"+"** icon (top-right) → **"New repository"**
3. Fill in the form:
   - **Repository name:** `ai-bi-kpi-platform`
   - **Description:** `Agentic AI Business Intelligence Platform — LangGraph + Groq + Serper + Gradio`
   - **Visibility:** ✅ Public (or Private — your choice)
   - **Initialize:** ❌ Do NOT check "Add a README" (we already have one)
   - **Add .gitignore:** ❌ None (we already have one)
   - **License:** ❌ None (we already have one)
4. Click **"Create repository"**

You will see a page with your new empty repo URL like:
```
https://github.com/YOUR_USERNAME/ai-bi-kpi-platform.git
```
**Keep this page open — you'll need the URL in Step 5.**

---

## STEP 4 — Organise Your Project Files

Create a folder on your computer and place all these files inside it:

```
ai-bi-kpi-platform/          ← Create this folder
├── AI_BI_Platform.ipynb     ← Colab notebook
├── ai_bi_platform.py        ← Python script
├── requirements.txt         ← Dependencies
├── .env.example             ← API key template
├── .gitignore               ← Git ignore rules
├── LICENSE                  ← MIT License
└── README.md                ← Project documentation
```

> ⚠️ Do NOT create a `.env` file yet — that will be created locally and must NEVER be committed to GitHub.

---

## STEP 5 — Initialise Git and Push to GitHub

Open your Terminal / Git Bash and navigate to your project folder:

```bash
# Navigate to your project folder
cd path/to/ai-bi-kpi-platform

# Example on Windows:
# cd C:\Users\YourName\Documents\ai-bi-kpi-platform

# Example on Mac/Linux:
# cd ~/Documents/ai-bi-kpi-platform
```

Now run these commands **one by one**:

```bash
# 1. Initialise a new Git repository
git init

# 2. Add all files to staging
git add .

# 3. Verify what will be committed (optional but recommended)
git status

# 4. Create your first commit
git commit -m "🚀 Initial commit: AI Business Intelligence & KPI Monitoring Platform"

# 5. Rename the default branch to 'main'
git branch -M main

# 6. Connect to your GitHub repository
#    (Replace YOUR_USERNAME with your actual GitHub username)
git remote add origin https://github.com/YOUR_USERNAME/ai-bi-kpi-platform.git

# 7. Push to GitHub
git push -u origin main
```

**You will be prompted for credentials:**
- **Username:** Your GitHub username
- **Password:** Your GitHub Personal Access Token (NOT your password — see Step 5a below)

---

## STEP 5a — Create a GitHub Personal Access Token (PAT)

GitHub no longer accepts passwords for Git operations. You need a PAT:

1. Go to **GitHub → Settings** (click your profile photo → Settings)
2. Scroll down → Click **"Developer settings"** (bottom-left)
3. Click **"Personal access tokens"** → **"Tokens (classic)"**
4. Click **"Generate new token (classic)"**
5. Fill in:
   - **Note:** `git-push-token`
   - **Expiration:** 90 days (or No expiration)
   - **Scopes:** ✅ Check **`repo`** (full repository access)
6. Click **"Generate token"**
7. **Copy the token immediately** — you won't see it again!

Use this token as your password when Git prompts for credentials.

**Save your credentials to avoid re-entering them:**
```bash
# Windows
git config --global credential.helper manager

# macOS
git config --global credential.helper osxkeychain

# Linux
git config --global credential.helper store
```

---

## STEP 6 — Verify Your Upload

1. Refresh your GitHub repository page
2. You should see all your files listed
3. The README.md will render automatically as the project homepage

Your repository URL will be:
```
https://github.com/YOUR_USERNAME/ai-bi-kpi-platform
```

---

## STEP 7 — Update the README with Your Username

Now update two things in `README.md`:

**A. Colab badge URL** — find this line and replace `YOUR_USERNAME`:
```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/ai-bi-kpi-platform/blob/main/AI_BI_Platform.ipynb)
```

**B. License copyright** — in `LICENSE` file, replace `YOUR_NAME`:
```
Copyright (c) 2025 YOUR_NAME
```

Then push the update:
```bash
git add README.md LICENSE
git commit -m "docs: update username in README and LICENSE"
git push
```

---

## STEP 8 — Add Repository Topics (Optional but Recommended)

Topics help people discover your project:

1. On your GitHub repo page, click the **⚙️ gear icon** next to "About"
2. Add these topics:
   ```
   langraph  groq  llama  agentic-ai  business-intelligence
   kpi-monitoring  gradio  plotly  anomaly-detection  python
   multi-agent  llm  ai-dashboard  faiss  serper
   ```
3. Click **"Save changes"**

---

## STEP 9 — Enable GitHub Pages (Optional)

Turn your README into a project website:

1. Go to **Settings** tab in your repository
2. Scroll to **"Pages"** section
3. Under **Source**, select **"Deploy from a branch"**
4. Branch: `main` / Folder: `/ (root)`
5. Click **Save**

Your project site will be live at:
```
https://YOUR_USERNAME.github.io/ai-bi-kpi-platform/
```

---

## 🔄 Future Updates — How to Push Changes

Whenever you make changes to your files:

```bash
# Check what changed
git status

# Stage all changes
git add .

# Or stage specific files
git add AI_BI_Platform.ipynb

# Commit with a descriptive message
git commit -m "feat: add XYZ feature"

# Push to GitHub
git push
```

### Commit Message Conventions (Professional)
```
feat:     New feature
fix:      Bug fix
docs:     Documentation update
refactor: Code restructure
perf:     Performance improvement
chore:    Maintenance / dependency updates
```

---

## ❓ Troubleshooting

**"remote origin already exists" error:**
```bash
git remote remove origin
git remote add origin https://github.com/YOUR_USERNAME/ai-bi-kpi-platform.git
```

**"rejected — non-fast-forward" error:**
```bash
git pull origin main --rebase
git push
```

**"Permission denied" error:**
- Make sure you're using your Personal Access Token (not your password)
- Regenerate your PAT if it expired

**Files not showing on GitHub:**
- Check `.gitignore` — your file might be excluded
- Run `git status` to see untracked files
- Run `git add filename` then `git commit` and `git push`

---

## ✅ Checklist

- [ ] Git installed and configured with name + email
- [ ] GitHub repository created (empty, no README)
- [ ] All project files in one local folder
- [ ] `git init` → `git add .` → `git commit` → `git push` completed
- [ ] Files visible on GitHub
- [ ] README renders correctly with all badges
- [ ] Colab badge URL updated with your username
- [ ] Repository topics added
- [ ] `.env` file is NOT in the repository (check!)

---

*Your project is now live on GitHub! Share the link on LinkedIn, your portfolio, and resume.*
