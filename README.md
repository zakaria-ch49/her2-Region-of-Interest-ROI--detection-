# ROI HER2 — extraction, fine-tuning et évaluation (2 notebooks)

Ce dépôt contient **deux notebooks** qui vont ensemble :

- [Model_EfficientNet.ipynb](Model_EfficientNet.ipynb) : extraction de patches + **fine-tuning** d’un modèle (ROI vs non‑ROI) et sauvegarde du meilleur poids.
- [Extract_ROI.ipynb](Extract_ROI.ipynb) : **inférence** sur une WSI, génération d’une carte de probabilités ROI, comparaison à l’annotation XML (Precision/Recall/F1) + visualisations.

## Prérequis

### Python / Notebook
- Python (avec Jupyter ou VS Code Notebooks).
- Le code utilise `mps` (Metal) si disponible sur Mac, sinon CPU.

### Dépendances Python
Les imports utilisés dans les notebooks couvrent notamment :
- `torch`, `torchvision`, `timm`
- `openslide-python`
- `shapely`
- `scikit-learn`
- `tqdm`, `numpy`, `Pillow`, `matplotlib`, `pandas`

> Dans [Model_EfficientNet.ipynb](Model_EfficientNet.ipynb) il y a une cellule `pip install` commentée (à activer si besoin).

### OpenSlide (lib système)
`openslide-python` nécessite aussi la librairie OpenSlide côté système.

- macOS (Homebrew) :
  - `brew install openslide`
  - puis `pip install openslide-python`

## Données attendues

Les notebooks partent du dossier `PKG - HER2 tumor ROIs_v3/`. Pour l’entraînement, le minimum attendu est :

- `Yale_HER2_cohort/SVS/` : fichiers `.svs`
- `Yale_HER2_cohort/Annotations/` : fichiers `.xml` correspondants

Le notebook d’entraînement associe `.svs` et `.xml` en **matchant le nom de base** (ex. `S15-28568.svs` ↔ `S15-28568.xml`).

## 1) Model_EfficientNet.ipynb — entraînement / fine-tuning

### Objectif
Entraîner un classifieur binaire **ROI / non‑ROI** sur des patches histologiques, en tenant compte du déséquilibre (beaucoup plus de non‑ROI que de ROI).

### Ce que fait le notebook
1. **Charge** des paires `(WSI .svs, annotation .xml)`.
2. **Extrait** des patches `224×224` sur une grille (niveau `MAGNIFICATION_LEVEL`).
3. **Filtre** les patches trop “blancs” (peu de tissu) via `TISSUE_THRESHOLD`.
4. **Labelise** chaque patch avec une règle simple :
   - on prend le **centre** du patch
   - ROI (`1`) si le point tombe dans un polygone annoté (Shapely `contains`), sinon non‑ROI (`0`).
5. Construit un `Dataset` PyTorch avec **augmentations** (flip/rotation/color jitter) + normalisation ImageNet.
6. Split **train/val stratifié** et gestion du déséquilibre :
   - `WeightedRandomSampler` (ré‑échantillonnage)
   - `FocalLoss` (focus sur les exemples difficiles / minoritaires)
7. Fine‑tune **EfficientNet‑B0** (`timm`, `pretrained=True`, `num_classes=2`) avec :
   - AdamW
   - scheduler cosine (`CosineAnnealingLR`)
   - early stopping sur le **F1 validation**
8. Trace et sauvegarde les courbes d’apprentissage.

### Paramètres importants (à adapter)
- Chemins : `BASE_DIR`, `YALE_SVS_DIR`, `YALE_XML_DIR`, `MODEL_SAVE_PATH`
- Extraction : `PATCH_SIZE`, `MAGNIFICATION_LEVEL`, `TISSUE_THRESHOLD`, `MAX_PATCHES_PER_WSI`
- Entraînement : `BATCH_SIZE`, `LR`, `NUM_EPOCHS`, `PATIENCE`

### Sorties
- Modèle (meilleur F1 val) : `her2_efficientnet_best.pth`
- Courbes : `training_curves.png` (loss train/val + F1 val)

> Note : l’extraction stocke les patches en mémoire (liste de `PIL.Image`). Si ça devient lourd, le levier principal est `MAX_PATCHES_PER_WSI`.

## 2) Extract_ROI.ipynb — inférence / carte ROI + métriques

### Objectif
Appliquer le modèle entraîné sur **une WSI complète** pour produire une **carte ROI** (probabilité par patch), puis la comparer à une annotation XML (masque binaire) avec des métriques classiques.

### Ce que fait le notebook
1. Définit la config (chemins, seuils), ouvre une WSI (`WSI_PATH`) et affiche une miniature.
2. Charge le modèle `her2_efficientnet_best.pth` et le met en `eval()`.
3. Balaye la WSI patch par patch :
   - filtre “tissu” (proportion de pixels non blancs)
   - inférence → `softmax` → probabilité ROI
   - remplit une matrice `roi_map` (une case = un patch)
4. Lit le XML (`xml_path`), reconstruit les polygones et génère un masque `mask` sur la même grille.
5. Seuille `roi_map` avec `ROI_THRESHOLD` puis calcule : Accuracy / Precision / Recall / F1.
6. Produit plusieurs visualisations (dont un résumé comparatif) et les sauvegarde.

### Paramètres importants (à adapter)
- `WSI_PATH` et `xml_path` : actuellement écrits en dur (à changer selon la lame testée)
- `ROI_THRESHOLD` : règle directement le compromis precision/recall
- `TISSUE_THRESHOLD` : évite les zones de fond
- `PATCH_SIZE` : à garder cohérent avec l’entraînement

### Sorties
- Affichages Matplotlib : miniature, carte ROI, comparaison ROI vs annotation.
- Images sauvegardées à la racine du projet (voir fichiers déjà présents) :
  - `heatmap_resultats.png`
  - `radar_resultats.png`
  - `tableau_resultats.png`
  - `barres_groupees.png`

## Remarques pratiques

- Les chemins sont configurés pour une machine locale (`/Users/zakaria/...`) : si vous exécutez ailleurs, commencez par modifier les variables de chemin en début de notebook.
- L’inférence “full slide” peut être longue : pour valider rapidement, testez d’abord une seule WSI et vérifiez que les métriques bougent quand vous ajustez `ROI_THRESHOLD`.
