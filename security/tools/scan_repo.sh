#!/usr/bin/env bash
# Read-only security scan of the Transferner repo. Writes nothing, changes nothing, pushes nothing.
#
#   bash security/tools/scan_repo.sh            # scan the repo this script lives in
#   bash security/tools/scan_repo.sh /path/repo
#
# Uses gitleaks / semgrep when they are on PATH, and falls back to built-in grep checks otherwise,
# so it is useful on the ThinkPad (Windows/WSL) with nothing installed.
#
# Exit status: 0 = nothing new, 1 = at least one finding that is not a known/accepted one.
set -uo pipefail

REPO="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO" || { echo "no such repo: $REPO" >&2; exit 2; }
GIT="git -c safe.directory=* -c core.quotepath=off"
rc=0
hit() { rc=1; }

hr() { printf '\n=== %s\n' "$1"; }

hr "repo"
echo "path:   $REPO"
echo "head:   $($GIT rev-parse --short HEAD 2>/dev/null || echo '(not a git repo)')"
echo "remote: $($GIT remote get-url origin 2>/dev/null || echo none)"
echo "revs:   $($GIT rev-list --all 2>/dev/null | wc -l)"

# ---------------------------------------------------------------- secrets, all revisions
hr "secret-shaped FILES ever added (any branch)"
found=$($GIT log --all --diff-filter=A --name-only --pretty=format: 2>/dev/null | sort -u | grep -Ei \
  '\.(jks|keystore|p12|pfx|pem|key|env)$|id_rsa|id_ed25519|ml-env|secret|credential|\btoken\b|keystore\.properties|local\.properties|\.netrc' || true)
if [[ -n "$found" ]]; then echo "$found"; hit; else echo "none"; fi

hr "secret-shaped CONTENT across all revisions"
# S-03 (storePassword/keyPassword = "android") is a KNOWN finding; it is listed, not re-flagged,
# until the key is rotated. Everything else is new and fails the scan.
pat='BEGIN (RSA|EC|OPENSSH|DSA|PGP)? ?PRIVATE KEY|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|github_pat_|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|xox[baprs]-|storePassword|keyPassword|GBIF_PWD *=|[Pp]assword *[:=] *["'"'"'][^"'"'"']{3,}'
all=$($GIT grep -I -n -E "$pat" $($GIT rev-list --all 2>/dev/null) -- . ':!proposal/IEEEtran.cls' ':!security/' 2>/dev/null || true)
known=$(printf '%s\n' "$all" | grep -E 'build\.gradle\.kts:[0-9]+: *(store|key)Password = "android"' | wc -l)
other=$(printf '%s\n' "$all" | grep -vE 'build\.gradle\.kts:[0-9]+: *(store|key)Password = "android"' | grep -v '^$' || true)
echo "known (S-03, debug keystore password): $known occurrence(s) across history"
if [[ -n "$other" ]]; then echo "OTHER:"; printf '%s\n' "$other" | head -40; hit; else echo "other: none"; fi

if command -v gitleaks >/dev/null 2>&1; then
  hr "gitleaks (full history)"
  gitleaks detect --source . --redact --no-banner || hit
else
  echo
  echo "(gitleaks not installed -- 'go install github.com/gitleaks/gitleaks/v8@latest' for a deeper pass)"
fi

# ---------------------------------------------------------------- gitignore coverage
hr "gitignore coverage for secret patterns"
for p in '*.jks' '*.keystore' '*.p12' '*.pem' '*.key' '.env' 'keystore.properties' 'local.properties'; do
  if grep -qF -- "$p" .gitignore app/.gitignore 2>/dev/null; then
    printf '  ok      %s\n' "$p"
  else
    printf '  MISSING %s\n' "$p"; hit
  fi
done

hr ".gitattributes (line endings; the repo now has a Windows checkout)"
if [[ -f .gitattributes ]]; then echo "present"; else echo "MISSING -- shell scripts and gradlew will break on a CRLF checkout"; hit; fi

# ---------------------------------------------------------------- network posture
hr "cleartext + hardcoded hosts in shipped app code"
grep -rn -E 'http://|cleartextTrafficPermitted' app/app/src/main 2>/dev/null | grep -v schemas.android || echo "none"

hr "RFC1918 / tailnet literals outside tests and docs"
$GIT grep -I -n -E '192\.168\.[0-9]+\.[0-9]+|10\.[0-9]+\.[0-9]+\.[0-9]+|100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+|\.ts\.net' HEAD -- \
  . ':!proposal' ':!*.csv' ':!**/src/test/**' ':!security/' 2>/dev/null | cut -c1-160 || echo "none"

# ---------------------------------------------------------------- dangerous sinks
hr "unsafe deserialization / exec sinks (python)"
# \beval\( also matches model.eval() (torch: switch to inference mode), which is ~30 false
# positives in this repo. Method calls on an object are filtered; a bare eval(/exec( is kept.
grep -rn -E 'yaml\.load\(|yaml\.unsafe_load|pickle\.load|\beval\(|\bexec\(|shell=True|os\.system|verify=False|extractall' \
  src scripts tests --include=*.py 2>/dev/null | grep -vE '\.(eval|exec)\(' || echo "none"

hr "torch.load without weights_only (informational; torch>=2.6 defaults to True)"
grep -rn 'torch\.load' src --include=*.py 2>/dev/null | grep -v 'weights_only' | wc -l

hr "dynamic code loading in the app (must stay empty)"
grep -rn -E 'WebView|DexClassLoader|PathClassLoader|Runtime\.getRuntime\(\)\.exec|ProcessBuilder|System\.load\(' \
  app/app/src/main 2>/dev/null || echo "none"

hr "bundle path handling (S-04): containment checks present?"
if grep -rq 'canonicalPath' app/app/src/main/java/io/github/cyberneticmedic/transferner/data/BundleRepository.kt 2>/dev/null; then
  echo "containment check present"
else
  echo "MISSING -- manifest path/version flow into File() unvalidated (S-04)"; hit
fi

hr "update channel (S-01/S-02): signature + ordinal version checks present?"
if grep -rq -E 'Ed25519|Signature\.getInstance|verifiedText' app/app/src/main 2>/dev/null; then
  echo "signature verification present"
else
  echo "MISSING -- bundle metadata is unauthenticated (S-01)"; hit
fi
if grep -rq 'highestSerial\|newerThan(prefs' app/app/src/main 2>/dev/null; then
  echo "rollback protection present"
else
  echo "MISSING -- downgrade accepted (S-02)"; hit
fi

if command -v semgrep >/dev/null 2>&1; then
  hr "semgrep (auto config)"
  semgrep --config=auto --error --quiet src scripts app/app/src/main || hit
else
  echo
  echo "(semgrep not installed -- 'pipx install semgrep' for a deeper pass)"
fi

hr "result"
if [[ $rc -eq 0 ]]; then echo "no new findings"; else echo "findings above; see security/FINDINGS.md"; fi
exit $rc
