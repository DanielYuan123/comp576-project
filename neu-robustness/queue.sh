#!/bin/bash
# sequential experiment queue; finished runs are skipped automatically
cd /home/claude/proj
AUGS="none geo geo_photo geo_mixup geo_cutmix geo_randaug geo_augmix"
run(){ python3 train.py "$@" >> logs/train.log 2>&1; }
mkdir -p logs
PHASE=${1:-A}
if [ $PHASE = A ]; then for b in 100 20 50; do for a in $AUGS; do run --arch resnet18 --aug $a --budget $b --seed 0 --save; done; done; fi
if [ $PHASE = B ]; then for b in 100 20; do run --arch resnet18 --aug geo --budget $b --split random --seed 0
  for ar in efficientnet_b0 mobilenetv3_large resnet18_scratch resnet50 tinyvit_5m; do run --arch $ar --aug geo --budget $b --seed 0; done; done; fi
if [ $PHASE = C ]; then for b in 100 20 50; do for a in $AUGS; do run --arch resnet18 --aug $a --budget $b --seed 1; done; done
  for b in 100; do for a in $AUGS; do run --arch resnet18 --aug $a --budget $b --seed 2; done; done; fi
echo PHASE $PHASE FINISHED >> logs/train.log
