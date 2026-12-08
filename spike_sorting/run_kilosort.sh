#!/bin/bash
#SBATCH --job-name=kilosort
#SBATCH --account=yy3658
#SBATCH --chdir=/home/yy3658/NeuralWaveform
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 16
#SBATCH --gres=gpu:2
#SBATCH --time=15:00:00
#SBATCH --mem=60gb
#SBATCH --partition=issa
#SBATCH --nodelist=ax10
#SBATCH --output=/home/yy3658/HexPred/jobs/logs/kilosort_%A_%a.log

### Kilosort4 -> per-stimulus PSTHs -> single-unit h5 -> SU/MUA overlap cache, per session.
###   sbatch run_kilosort.sh West 20231016
###   sbatch run_kilosort.sh West_20231016_R_H00_P30
###   sbatch --array=0-1 run_kilosort.sh West_20231016_R_H00_P30 West_20240116_R_H01_P27
###   sbatch --array=0-$((N-1))%8 --export=ALL,SESSION_LIST=my_list.txt run_kilosort.sh
### run_dartsort.sh chains it with --export=MONKEY,DATE. Completed steps are skipped.

set -u
mkdir -p /home/yy3658/NeuralWaveform/jobs/logs/

# Session source, in priority order: "monkey date" args, session-name args (one per array
# task), MONKEY/DATE env, SESSION_LIST file (one per array task).
IDX=${SLURM_ARRAY_TASK_ID:-0}
if (( $# == 2 )) && [[ "$2" =~ ^[0-9]{8}$ ]]; then
  SESSIONS=("$1_$2"); IDX=0
elif (( $# >= 1 )); then
  SESSIONS=("$@")
elif [[ -n "${MONKEY:-}" && -n "${DATE:-}" ]]; then
  SESSIONS=("${MONKEY}_${DATE}"); IDX=0
else
  SESSION_LIST="${SESSION_LIST:-all_sessions_runnable.txt}"
  [[ -f "$SESSION_LIST" ]] || { echo "ERROR: no session given and $SESSION_LIST not found"; exit 1; }
  mapfile -t SESSIONS < <(grep -v '^[[:space:]]*$' "$SESSION_LIST")
fi
if (( IDX >= ${#SESSIONS[@]} )); then
  echo "task $IDX >= session count ${#SESSIONS[@]}; nothing to do"; exit 0
fi
SESS="${SESSIONS[$IDX]}"
monkey="${SESS%%_*}"
rest="${SESS#*_}"
date="${rest%%_*}"
[[ "$date" =~ ^[0-9]{8}$ ]] || { echo "ERROR: cannot parse monkey/date from '$SESS'"; exit 1; }
echo "=== [task $IDX] $SESS on $(hostname)  $(date '+%F %T') ==="
echo "monkey=$monkey date=$date"

# Staged dirs run_kilosort creates, so the trap below can remove them on SIGTERM/timeout.
STAGING_MANIFEST="/home/yy3658/NeuralWaveform/jobs/logs/staging_${SLURM_JOB_ID:-0}.manifest"
export NEURALWF_STAGING_MANIFEST="$STAGING_MANIFEST"
rm -f "$STAGING_MANIFEST" 2>/dev/null || true

# --- Mount the NAS shares for this monkey ---
# Do NOT add StrictHostKeyChecking=accept-new: these servers reset the connection.
# Layout: $NAS_ROOT/<monkey>/<monkey><tag>_<x>, tag 2 for .83 and 3 for .218, x the share's
# digit (1 if none). run_kilosort uses the first copy that has the .ap.bin.
SSHFS_OPTS="IdentityFile=$HOME/.ssh/id_ed25519,IdentitiesOnly=yes,reconnect,ServerAliveInterval=15,ServerAliveCountMax=6,TCPKeepAlive=yes,ConnectTimeout=10,Ciphers=aes128-gcm@openssh.com,Compression=no,big_writes,max_read=131072,cache=yes,kernel_cache,cache_timeout=115200"

NAS_SHARES=(  # share host tag
  "Bourgeois  129.236.163.83   2"
  "West       129.236.163.83   2"
  "West2      129.236.163.83   2"
  "West3      129.236.163.83   2"
  "Bourgeois  129.236.162.218  3"
  "Bourgeois2 129.236.162.218  3"
  "West       129.236.162.218  3"
  "West2      129.236.162.218  3"
)

mount_share() {
  local host="$1" share="$2" mnt="$3"
  mkdir -p "$mnt"
  echo "Mounting ${share} from ${host} at $mnt ..."
  sshfs "issalab@${host}:/${share}" "$mnt" -o "$SSHFS_OPTS"
  if ! mountpoint -q "$mnt" || ! ls "$mnt" >/dev/null 2>&1; then
    echo "ERROR: ${share} failed to mount at $mnt"
    return 1
  fi
}

# Per-task root: tasks packed on one node must not unmount each other's shares mid-read.
NAS_ROOT="$HOME/mounted_nas/task_${SLURM_JOB_ID:-0}_${IDX}"

NAS_MNTS=()
for entry in "${NAS_SHARES[@]}"; do
  read -r share host tag <<<"$entry"
  smonkey="${share%[0-9]}"
  [[ "$smonkey" == "$monkey" ]] || continue
  x="${share##*[!0-9]}"; [[ -z "$x" ]] && x=1
  mnt="$NAS_ROOT/${smonkey}/${smonkey}${tag}_${x}"
  if mount_share "$host" "$share" "$mnt"; then
    NAS_MNTS+=("$mnt")
  else
    echo "WARNING: skipping $mnt (mount failed); other copies may still serve this session"
  fi
done
(( ${#NAS_MNTS[@]} > 0 )) || { echo "ERROR: no NAS share mounted for monkey '$monkey'"; exit 1; }

# One recording per node stages to /local/neuralwf_staging (shared with run_dartsort);
# run_kilosort claims it atomically and reclaims it once stale, so never delete it here.
[[ -d /local ]] || { echo "ERROR: host /local missing"; exit 1; }
df -h /local || true

# Unmount and drop this task's staged copies on any exit, including SLURM's SIGTERM.
cleanup() {
  for m in "${NAS_MNTS[@]}"; do
    if mountpoint -q "$m" 2>/dev/null || stat "$m" >/dev/null 2>&1; then
      echo "--- unmounting NAS ($m) ---"
      fusermount -u "$m" 2>/dev/null || fusermount -uz "$m" 2>/dev/null || true
    fi
  done
  [[ -n "${NAS_ROOT:-}" ]] && rm -rf "$NAS_ROOT" 2>/dev/null || true
  # Only the two known staging names are removed. The /local slot is shared, so only when
  # stale (same 12 h rule as run_kilosort) to never drop a live sibling's stage.
  local stale_min="${NEURALWF_LOCAL_STALE_MIN:-720}"
  if [[ -f "$STAGING_MANIFEST" ]]; then
    while IFS= read -r staged; do
      case "$staged" in
        /local/neuralwf_staging)
          [[ -e "$staged" ]] || continue
          if [[ -n "$(find "$staged" -type f -mmin "-${stale_min}" -print -quit 2>/dev/null)" ]]; then
            echo "keeping /local slot (live, likely a sibling): $staged"; continue
          fi
          ;;
        */rec_ppx.staging.${SLURM_JOB_ID:-0}) ;;
        *) echo "skip non-staging path in manifest: $staged"; continue ;;
      esac
      [[ -e "$staged" ]] && { echo "releasing staged copy: $staged"; rm -rf "$staged" 2>/dev/null || true; }
    done < "$STAGING_MANIFEST"
    rm -f "$STAGING_MANIFEST" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'trap - EXIT; cleanup; exit 143' TERM INT

# Bind the per-task NAS root and the node's real /local (not a per-task subdir, or every
# task would claim the /local slot).
SIF=~/vscode.sif
PYTHON_BIN=/home/yy3658/shared_env/data_processing/bin/python
PYTHON="apptainer exec \
  -B /run:/run \
  --mount type=bind,src=/mnt/smb/locker/issa-locker,dst=/mnt/smb/locker/issa-locker \
  --mount type=bind,src=/share/issa,dst=/share/issa \
  --mount type=bind,src=$NAS_ROOT,dst=$NAS_ROOT \
  --mount type=bind,src=/local,dst=/local \
  --nv $SIF $PYTHON_BIN"
export NEURALWF_NAS_ROOT="$NAS_ROOT"
export PYTHONUNBUFFERED=1

# Run this checkout, not the stale site-packages copy. sbatch runs a spool copy of this
# script, so its real path comes from scontrol.
SCRIPT_PATH="$(scontrol show job "${SLURM_JOB_ID:-}" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -1)"
[ -f "$SCRIPT_PATH" ] || SCRIPT_PATH="${BASH_SOURCE[0]}"
PKG_PARENT="${NEURALWF_PKG_PARENT:-$(dirname "$(dirname "$(cd "$(dirname "$SCRIPT_PATH")" && pwd)")")}"
cd "$PKG_PARENT"
export PYTHONPATH="$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}"
echo "Package parent: $PKG_PARENT  GPUs: ${CUDA_VISIBLE_DEVICES:-unset}"

# run_step <label> <module> [extra args]: runs one stage and logs its exit code.
run_step() {
  echo "--- $1: $SESS ---"
  $PYTHON -m "data_analysis_tools_mkTurk.$2" --monkey "$monkey" --date "$date" "${@:3}"
  local rc=$?
  echo "--- [task $IDX] $SESS $1 exit code: $rc ($(date '+%F %T')) ---"
  return $rc
}

# Each stage runs only if the previous one succeeded. Only the sort sets the job's exit status.
run_step kilosort spike_sorting.run_kilosort
RC=$?
(( RC == 0 )) \
  && run_step by_stim analyze_bystim --source kilosort \
  && run_step process_ks_data spike_sorting.process_ks_data \
  && run_step su_mua_overlap spike_sorting.su_mua_overlap --skip-existing

echo "--- [task $IDX] $SESS done ($(date '+%F %T')) ---"
exit $RC
