#!/usr/bin/env python3
"""
WBCIC 消融实验入口 (rev2)

真正的逻辑在上一级的 ablation_common.py，三组实验共用同一份代码，
从根本上消除"三组方法论不一致 / 改了 A 目录却 import 到 B 目录"的问题。

用法：
  python ablation_WBCIC.py                       # 全部 6 组
  python ablation_WBCIC.py --only exp03
  python ablation_WBCIC.py --subjects 001,007,025 --epochs 40
"""

import os
import sys
import runpy

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.argv = [sys.argv[0]] + sys.argv[1:] + ['--dir', _HERE,
                                           '--student_module',
                                           'student_single_binary_new_backbone_wo_EA']
runpy.run_path(os.path.join(os.path.dirname(_HERE), 'ablation_common.py'),
               run_name='__main__')
