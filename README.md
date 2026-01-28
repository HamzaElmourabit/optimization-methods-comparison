# Optimisation Numérique 3D

Projet d'étude sur les algorithmes d'optimisation numérique en 3 dimensions, comparant différentes méthodes d'optimisation appliquées aux fonctions de Rosenbrock et Himmelblau.

## 📋 Description

Ce projet implémente et compare plusieurs algorithmes d'optimisation :
- Méthodes de gradient
- Optimisation de Newton
- Algorithmes de recherche linéaire

### Fonctions testées
- **Rosenbrock 3D** : fonction classique pour tester les optimiseurs
- **Himmelblau 3D** : fonction avec plusieurs minima locaux

## 📁 Structure du projet

```
.
├── README.md                # Ce fichier
├── requirements.txt         # Dépendances Python
├── .gitignore              # Fichiers à ignorer
├── src/                    # Code source principal
│   └── code.py            # Implémentation des algorithmes
├── docs/                   # Documentation
│   └── main.tex           # Rapport LaTeX
├── tests/                  # Tests unitaires
└── results/               # Résultats et graphiques
```

## 🚀 Installation

### Prérequis
- Python 3.8+
- pip

### Setup
```bash
git clone <repository-url>
cd <repository-name>
pip install -r requirements.txt
```

## 💻 Utilisation

```python
from src.code import rosenbrock_3d, rosenbrock_3d_grad
import numpy as np

# Exemple d'utilisation
x0 = np.array([0.0, 0.0, 0.0])
result = rosenbrock_3d(x0)
gradient = rosenbrock_3d_grad(x0)
```

## 📊 Résultats

Voir le rapport complet dans `docs/main.tex` pour une analyse détaillée des résultats.

