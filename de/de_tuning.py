"""
Differential Evolution (DE) Tuning for U-Net Architecture

PARAMETERS TO EXPLORE:
    F  (mutation factor)   : try 0.4, 0.6, 0.8, 1.0
    CR (crossover rate)    : try 0.5, 0.7, 0.9
    population_size        : try 10, 20

Keep MAX_ITER and SEED constant so results are comparable
"""

import os
import sys
import csv
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from itertools import product

from de import DE 
from classic_unet_activation import Default
from train import train_and_validate

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from BatchDataReader import CubeDataset
from options.train_options import TrainOptions

# progress bar
from tqdm import tqdm

results_dir = 'results'
if not os.path.exists(results_dir):
    os.makedirs(results_dir)
    print(f"Created: {results_dir}")

MAX_ITER = 2
SEED     = 42
DIM      = 3   
BOUNDS   = [(0.0, 1.0) for _ in range(DIM)]  # keep DE bounds normalized between 0 and 1

# Step 1: DE Grid Search Parameters
PARAM_GRID = {
    'F':               [0.6, 0.8],  # mutation factor  
    'CR':              [0.5, 0.7],  # crossover rate      
    'population_size': [10, 20],  # must be >= 4 to pick 3 distinct individuals
}

# These are the configurations that can be part of the initial DE population
PARAM_CONFIG = {
    'activation': {'type': 'choice', 'options': ['ReLU', 'LeakyReLU', 'PReLU']},
    'base_channels': {'type': 'choice', 'options': [32, 64, 128, 256]},
    # 'num_layers': {'type': 'choice', 'options': [3, 4, 5]},
    'lr': {'type': 'range', 'min': 1e-4, 'max': 1e-2}
}

# Step 2: Continuous to Discrete Mapping
def decode_unet_theta(theta):
    """
    Maps DE dimensions to UNET parameters
    """
    params = {}
    keys = list(PARAM_CONFIG.keys())
    
    for i, key in enumerate(keys):
        val = theta[i]
        config = PARAM_CONFIG[key]
        
        if config['type'] == 'choice':
            idx = int(val * len(config['options']))
            idx = min(idx, len(config['options']) - 1)
            params[key] = config['options'][idx]
        
        elif config['type'] == 'range':
            params[key] = config['min'] + val * (config['max'] - config['min'])

    # params only has ReLU at the moment, need to add more
    if params['activation'] == 'ReLU': 
        params['activation_obj'] = nn.ReLU
    elif params['activation'] == 'LeakyReLU': 
        params['activation_obj'] = lambda: nn.LeakyReLU(0.01)
    else: 
        params['activation_obj'] = nn.PReLU
        
    return params

# Step 3: Load Data (Placeholders) 
def load_data(opt):
    """
    From BatchDataReader.CubeDataset
    """
    train_dataset = CubeDataset(
        data_dir=opt.dataroot, 
        data_id=opt.train_ids, 
        data_size=opt.data_size, 
        modality=opt.modality_filename, 
        is_dataaug=True
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=4
    )
    
    valid_dataset = CubeDataset(
        data_dir=opt.dataroot, 
        data_id=opt.val_ids, 
        data_size=opt.data_size, 
        modality=opt.modality_filename, 
        is_dataaug=False
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=1, shuffle=False, num_workers=4
    )
    return train_loader, valid_loader

# Step 4: Define Fitness Function 
def make_fitness(train_loader, val_loader):
    def fit(theta):
        params = decode_unet_theta(theta)
        model = Default.unet(activation=params['activation_obj'])
        score = train_and_validate(
            model=model, 
            lr=params['lr'], 
            train_loader=train_loader, 
            val_loader=val_loader,
            num_epochs=3
        )
        return score
    return fit

# Step 5: Run DE for every combination 
def run_grid(fit_fn):
    keys   = list(PARAM_GRID.keys())
    combos = list(product(*PARAM_GRID.values()))
    print(f"Running {len(combos)} DE configurations ({MAX_ITER} generations each)...\n")

    results = []

    # progress bar
    for i, combo in tqdm(enumerate(combos, 1), total=len(combos), desc="Grid Search"):
        params = dict(zip(keys, combo))
        label  = f"F={params['F']}  CR={params['CR']}  pop={params['population_size']}"
        print(f"  [{i}/{len(combos)}]  {label} ...", end=' ', flush=True)

        de = DE(
            fit_fn, BOUNDS,
            population_size=params['population_size'],
            max_iter=MAX_ITER,
            F=params['F'],
            CR=params['CR'],
            seed=SEED,
        )
        best_theta, best_fit, history = de.optimise()
        print(f"Best Validation Score: {best_fit:.4f}")

        results.append({
            'label':        label,
            'params':       params,
            'best_fitness': best_fit,
            'best_theta':   best_theta,
            'history':      history,
            'n_evals':      de.n_evals if hasattr(de, 'n_evals') else (params['population_size'] * MAX_ITER),
        })
    return results

# Step 6: Plot Convergence 
def plot_convergence(results):
    fig, ax = plt.subplots(figsize=(11, 9))
    for r in sorted(results, key=lambda x: x['best_fitness'], reverse=True):
        evals = np.linspace(0, r['n_evals'], len(r['history']))
        ax.plot(evals, r['history'], linewidth=1.5,
                label=f"{r['label']}  ({r['best_fitness']:.4f})")
    
    ax.set(title=f'DE — U-Net Optimization Convergence',
           xlabel='Model Evaluations', ylabel='Best Validation Score')
    plt.legend(bbox_to_anchor=(1.00625 , 0.5), loc='center left')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/unet_de_convergence.png', bbox_inches='tight')
    plt.close()
    print(f"\nSaved: results/unet_de_convergence.png")

# Step 7: Save & Print Summary 
def save_results(results):
    ranked = sorted(results, key=lambda x: x['best_fitness'], reverse=True)

    with open(f'results/unet_de_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rank', 'F', 'CR', 'population_size', 'best_score', 'n_evals'])
        for rank, r in enumerate(ranked, 1):
            writer.writerow([rank, r['params']['F'], r['params']['CR'],
                             r['params']['population_size'], f"{r['best_fitness']:.4f}", r['n_evals']])
    
    best = ranked[0]
    np.save(f'results/unet_best_theta.npy', best['best_theta'])
    return best

def print_summary(results, best):
    ranked = sorted(results, key=lambda x: x['best_fitness'], reverse=True)
    print("\n=== DE Results (ranked by Validation Score) ===")
    print(f"  {'Rank':<5} {'F':<6} {'CR':<6} {'Pop':<6} {'Best Score':>10}")
    print("  " + "-" * 42)
    for rank, r in enumerate(ranked, 1):
        star = " <- BEST" if rank == 1 else ""
        print(f"  {rank:<5} {r['params']['F']:<6} {r['params']['CR']:<6} "
              f"{r['params']['population_size']:<6} {r['best_fitness']:>10.4f}{star}")

    print("\n=== Best U-Net Architecture Discovered ===")
    p = decode_unet_theta(best['best_theta'])
    print(f"  Activation Function : {p['activation']}") 
    print(f"  Base Channel Size   : {p['base_channels']}")
    print(f"  Learning Rate       : {p['lr']:.6f}")

if __name__ == '__main__':
    opt = TrainOptions().parse()
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader, val_loader = load_data(opt)
    fit_fn = make_fitness(train_loader, val_loader)
    results = run_grid(fit_fn)
    
    plot_convergence(results)
    best = save_results(results)
    print_summary(results, best)