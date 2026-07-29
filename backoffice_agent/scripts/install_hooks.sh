#!/usr/bin/env bash
#
# Install the pre-commit hook that runs scripts/check_no_secrets.py.
#
# Git hooks live in .git/hooks/ and are not part of the repository, so they do
# not travel with a clone. That is why the check itself is a committed script
# and the hook is only the trigger: the script is the auditable artifact, and
# anyone can run it by hand or wire it into CI. Run this once per clone.
#
# The hook is repository-wide, not scoped to backoffice_agent/. That is
# deliberate. A key pasted into any project in this repo is equally
# compromised, and a check that only guards one directory invites the mistake
# of pasting it one level up.

set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
hooks_dir="$(git rev-parse --git-path hooks)"
hook_path="${hooks_dir}/pre-commit"
marker="check_no_secrets.py"

mkdir -p "${hooks_dir}"

if [[ -f "${hook_path}" ]] && ! grep -q "${marker}" "${hook_path}"; then
  echo "A pre-commit hook already exists and is not ours:" >&2
  echo "  ${hook_path}" >&2
  echo "Refusing to overwrite it. Add this line to it by hand instead:" >&2
  echo "  python3 backoffice_agent/scripts/check_no_secrets.py || exit 1" >&2
  exit 1
fi

cat > "${hook_path}" <<'HOOK'
#!/usr/bin/env bash
# Installed by backoffice_agent/scripts/install_hooks.sh. Safe to delete, at
# the cost of the only thing standing between a pasted key and the git history.
set -euo pipefail

checker="$(git rev-parse --show-toplevel)/backoffice_agent/scripts/check_no_secrets.py"

# The checker is not present on every branch. Skip rather than block the
# commit, so switching to a branch without this project still works.
if [[ ! -f "${checker}" ]]; then
  exit 0
fi

python3 "${checker}"
HOOK

chmod +x "${hook_path}"

echo "Installed pre-commit hook at ${hook_path}"
echo "It runs backoffice_agent/scripts/check_no_secrets.py on every commit."
echo "Check it works:  cd ${repo_root} && git commit --allow-empty -m test"
