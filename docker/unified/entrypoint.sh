#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
python=/opt/envs/vllm034-cu130/bin/python3.12
launcher=/opt/tritonserver/unified/launch.py
case "${1-}" in
    tritonserver|/opt/tritonserver/bin/tritonserver)
        shift
        set -- "$python" -I "$launcher" --core --exec /opt/tritonserver/bin/tritonserver "$@"
        ;;
esac
# Hooks use the common inference runtime. The server switches loader paths before exec.
exec "$python" -I "$launcher" --exec \
    /bin/bash /opt/nvidia/nvidia_entrypoint.sh "$@"
