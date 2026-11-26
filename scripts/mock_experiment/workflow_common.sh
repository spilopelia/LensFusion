#!/usr/bin/env bash
# Shared shell-only submission helpers for the generic mock workflow.
# Scientific configuration remains in Hydra; this file owns no science.

mock_workflow_repo_root() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  (cd "${here}/../.." && pwd)
}

mock_workflow_python() {
  if [[ -n "${MOCK_WORKFLOW_PYTHON:-}" ]]; then
    "${MOCK_WORKFLOW_PYTHON}" "$@"
    return
  fi
  if command -v conda >/dev/null 2>&1; then
    if [[ "${CONDA_DEFAULT_ENV:-}" == "${MOCK_CONDA_ENV:-Lensfusion}" ]]; then
      # The requested interpreter is already active; avoid a nested conda run.
      python "$@"
      return
    fi
    conda run --no-capture-output -n "${MOCK_CONDA_ENV:-Lensfusion}" python "$@"
    return
  fi
  python "$@"
}

mock_workflow_compose() {
  local output="$1"
  shift
  mock_workflow_python scripts/mock_experiment/compose_mock_config.py --output "${output}" -- "$@"
  # Curation is scientific state stored in an editable repository YAML. Freeze
  # its exact reviewed contents into the resolved submission config so queued
  # jobs cannot silently consume later edits at the same registry path.
  mock_workflow_python scripts/mock_experiment/freeze_mock_curation_config.py \
    --resolved-config "${output}"
}

mock_workflow_persist_snapshot() {
  local resolved="$1"
  local campaign_root="$2"
  local config_sha256="$3"
  local dir="${campaign_root}/workflow/configs"
  local target="${dir}/${config_sha256}.yaml"
  mkdir -p "${dir}"
  if [[ ! -f "${target}" ]]; then
    local tmp="${target}.tmp.$$"
    cp "${resolved}" "${tmp}"
    mv "${tmp}" "${target}"
  fi
  printf '%s\n' "${target}"
}

mock_workflow_verify_snapshot() {
  local snapshot="$1"
  shift
  if [[ ! -f "${snapshot}" ]]; then
    echo "ERROR: resolved mock config snapshot is missing: ${snapshot}" >&2
    return 2
  fi
  local current
  current="$(mktemp "${TMPDIR:-/tmp}/mock-config-drift.XXXXXX.yaml")"
  if mock_workflow_compose "${current}" "$@"; then
    :
  else
    local rc=$?
    rm -f "${current}"
    return "${rc}"
  fi
  local expected_sha current_sha
  if expected_sha="$(mock_workflow_python scripts/mock_experiment/mock_campaign_config.py \
      --resolved-config "${snapshot}" --format sha256)"; then
    :
  else
    local rc=$?
    rm -f "${current}"
    return "${rc}"
  fi
  if current_sha="$(mock_workflow_python scripts/mock_experiment/mock_campaign_config.py \
      --resolved-config "${current}" --format sha256)"; then
    :
  else
    local rc=$?
    rm -f "${current}"
    return "${rc}"
  fi
  rm -f "${current}"
  if [[ "${expected_sha}" != "${current_sha}" ]]; then
    echo "ERROR: Hydra config drift detected between submission snapshot and job start." >&2
    echo "  submitted=${expected_sha}" >&2
    echo "  current=${current_sha}" >&2
    echo "Re-submit the stage from the current repository/config state." >&2
    return 3
  fi
}
