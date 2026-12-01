# Méthodes d'optimisation du premier ordre pour la régression à grande échelle

Projet du cours *Optimisation mathématique pour l'apprentissage*, Master 2 Recherche Opérationnelle et Optimisation (Université Paul Sabatier / ENAC), 2025-2026.

**Objectif :** implémenter soi-même, en NumPy, les algorithmes d'optimisation utilisés pour entraîner les modèles d'apprentissage, et comparer leur vitesse de convergence sur un problème de régression (2 000 observations, 100 variables).

## Algorithmes implémentés

| Problème | Algorithme | Particularité |
|---|---|---|
| Régression linéaire (moindres carrés) | Descente de gradient | Méthode de référence |
| Régression linéaire | Gradient accéléré de Nesterov | Ajoute un terme d'inertie |
| LASSO (régularisation L1, non différentiable) | Descente de sous-gradient | Gère la non-différentiabilité |
| LASSO | Gradient proximal (ISTA) | Opérateur proximal de la norme L1 (seuillage doux) |

La solution exacte des moindres carrés, obtenue en résolvant les équations normales, sert de référence pour mesurer l'écart à l'optimum.

## Résultats

**Accélération de Nesterov :** le gradient accéléré atteint la précision machine en **environ 35 itérations**, contre **environ 400** pour la descente de gradient classique, soit une convergence plus de 10 fois plus rapide.

![Gradient vs gradient accéléré](figures/gradient_vs_accelere.png)

**LASSO :** sur ces données, le sous-gradient et le gradient proximal convergent vers la même valeur de l'objectif à une vitesse comparable. L'intérêt du gradient proximal est structurel : son opérateur de seuillage produit des coefficients exactement nuls, alors que le sous-gradient oscille autour de zéro.

![Sous-gradient vs gradient proximal](figures/sous_gradient_vs_proximal.png)

**Pas d'apprentissage :** une dernière expérience compare 7 valeurs du pas (de 0,001 à 0,5) et montre le compromis entre vitesse de convergence et stabilité.

Le [rapport](docs/rapport.pdf) présente aussi les variantes stochastiques (SGD, mini-batch) et la classification SVM.

## Lancer le projet

```bash
pip install -r requirements.txt
jupyter notebook first_order_methods_regression.ipynb
```

Les données sont générées par le notebook (`sklearn.datasets.make_regression`) : aucun téléchargement nécessaire. L'exécution complète prend moins d'une minute.

## Technologies

Python · NumPy · scikit-learn · matplotlib

## Auteurs

Ángel García Urbán, Ahmed Kandji
