# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run the archived evaluator unchanged except for explicitly reserving the claimed port."""
from functools import partial
import os
import eval_online_seedtts as pinned

if __name__ == '__main__':
    pinned.OmniServer = partial(pinned.OmniServer, port=int(os.environ['PORT']))
    pinned.main()
