# Dissertation

## SETUP

```
cd uber_rl
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## How to run

- ### Enter venv

```
# if not yet
cd uber_rl
source venv/bin/activate
```

- ### Train

```
python train.py
```

#### TensorBoard (in another terminal)

```
cd uber_rl
source venv/bin/activate
tensorboard --logdir logs/tensorboard/g6_p2_par2
# change "/g6_p2_par2" to current config
# open http://localhost:6006
```

- ### Evaluate

#### This saves a timestamped JSON to results/metrics/ and saves plots to results/plots/

```
python evaluate.py
```

- ### Visualize (GIFS)

#### This saves GIFs to results/

```
python visualize.py
```

- ### Compare

#### This reads all JSONs in results/metrics/ and produces updated comparison plots in results/plots/comparisons/

```
python compare.py
```