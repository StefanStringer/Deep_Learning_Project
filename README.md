# CombinedEnv-v1 and miniVLA

## CombinedEnv-v1
- A maniskill based environment with a robot arm with 7-DoF (Degrees of Freedom) arm and 2-DoF gripper called "Franka Emika Panda", a red cube, a blue cube, a red-white ring target and a green sphere target.
- Include 5 simple task with mutiple prompt, under data_gen/tasks .

Run the bash command to collect data:
```
bash collect_data_miniVLA.sh
```

## miniVLA
- A lightweight VLA model with 0.5M trainable parameters.

Run training:
```
python -m training.train
```

Run validation:
```
python -m training.evaluate
```
