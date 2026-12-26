# Fiche récap — CNN-X-ray (au 26 décembre 2026)

Webcam en direct : un cadre que tu traces avec tes mains, et à l'intérieur ton corps apparaît en radiographie
(fond sombre, os lumineux). Inspiré d'un reel d'elivtley. Voir aussi le [schéma détaillé](SCHEMA.md).

## 1. Ce qui est construit

### Version Python (bureau)
| Étape | Fichier | Rôle | État |
|---|---|---|---|
| Capture | `xray/capture.py` | OpenCV, miroir, BGR → RGB | fait |
| Mains | `xray/hands.py` | MediaPipe Hand Landmarker, 21 points par main | fait |
| Cadre | `xray/frame_zone.py` | test d'entrée (paume, nez, épaules), hystérésis, fondu | fait |
| Corps | `xray/body.py` | MediaPipe Pose (33 points + masque), dans un thread | fait |
| Os | `xray/bones.py` | atlas d'os dessinés une fois (en mm) | fait |
| Rendu | `xray/render.py` | densité chair + os, halo, grain, palette (bleu, film, ambre, néon) | fait |
| Gestes | `gestures/` | CNN MobileNetV3 fine-tuné sur HaGRID, **94,7 %** en validation (15 epochs) | fait |
| Moteur | `xray/pipeline.py` | détection + geste + rendu, partagé par `app.py` et `app_gradio.py` | fait |
| Interface | `app_gradio.py` | Gradio local (onglets Webcam et Photo) | fait en local |

Gestes : ✌️ peace = palette suivante, ✊ fist = coupe l'effet, 🖐 palm = effet allumé.

### Version navigateur (`web/`, statique)
- **three.js** pour la 3D, **MediaPipe Tasks** (mains, visage, corps), **onnxruntime-web** pour le CNN de gestes exporté en ONNX
  (identique à PyTorch sur 283/283 images).
- **Crâne 3D** (NIH 3DPX-020591) posé sur la tête grâce à la matrice de pose du visage, lissé (filtre One Euro).
- **Mains 3D** (NIH 3DPX-016815) : 27 os reconnus automatiquement, chacun posé entre deux des 21 points MediaPipe ;
  la main gauche est le reflet du modèle droit.
- **Rendu radio en shader** : densité = gain / |n·v| (les bords d'un os, vus de biais, sont plus denses — comme une vraie radio).
- **Cadres** tracés à la pince des deux mains, figés au lâcher ; une main les déplace ou les redimensionne (coin, bord) ;
  jusqu'à 8 cadres ; sortir un cadre de l'image le supprime ; souris aussi (glisser, double-clic, Échap).
- **Squelette seul** dans le cadre, sur un **voile noir à 62 %** qui laisse deviner la vidéo.
- **Interface sans texte**, noire et métallique : lentille de démarrage avec anneau de progression, barre d'icônes.

## 2. Chronologie
| Commit | Contenu |
|---|---|
| `dfa3d81` | création du repo |
| `18c83fb` | effet X-ray + CNN de gestes |
| `6378b82` | 15 epochs par défaut (80,6 % → 94,7 %) |
| `1c2513a` | squelette du corps entier, rendu bleu |
| `5b5c6c2` | interface Gradio |
| `e2b77c3` | version navigateur : crâne 3D, cadre tracé à la main |
| (ce commit) | mains 3D, cadres multiples, squelette seul, voile noir, fiche et schéma |

## 3. Erreurs rencontrées et leçons
| Problème | Cause | Solution |
|---|---|---|
| Matrice de confusion à 80,6 % | trop peu d'epochs, données mal préparées | `prepare_data.py` corrigé, 15 epochs → 94,7 % |
| Caméra refusée au lancement de `app.py` | autorisation macOS | autoriser le terminal dans Réglages → Confidentialité → Caméra |
| Space Gradio Hugging Face impossible | les Spaces Gradio demandent maintenant un compte PRO | passer par une version **statique** (HTML/JS), gratuite |
| Crâne de 30 cm | orientation automatique fausse | matrice fixe + vérifications anatomiques (mâchoire en bas, nez devant) |
| Pommettes asymétriques | repères pas sur l'axe de symétrie | tous les repères recentrés sur l'axe |
| Modèle NIH pas en cm | unités inconnues | mise à l'échelle : nasion → menton = 12,5 cm |
| Crâne surexposé | gains trop forts | gains baissés, compression 0,92·(1 − e^(−1,3x)) |
| Boucle cassée pendant les tests (écran noir) | timestamps MediaPipe non croissants injectés par le test | recharger ; `try/catch` + compteur d'erreurs dans la boucle |
| Un clic à côté effaçait le cadre | clic traité comme un tracé | un tracé ne commence qu'après 6 px de glisser |
| Le cadre traînait quand la main sautait | lissage appliqué à un saut | le filtre se réinitialise au-delà de 12 % de la diagonale |
| Bord saisi peu visible sur la radio | trait blanc sur fond clair | contour sombre sous le trait lumineux |
| Téléchargement Python refusé (certificat) | proxy avec certificat auto-signé | télécharger avec `curl` |
| Pas de scipy | — | composantes connexes et décimation réécrites en numpy |
| Os trop transparents en mode squelette seul | seuil d'opacité trop bas | `smoothstep(0.04, 0.34, d)` |

## 4. Concepts appris
- **Fine-tuning** d'un CNN pré-entraîné (timm), augmentation, matrice de confusion, export **ONNX**.
- **Hystérésis** : seuil pour fermer la pince < seuil pour l'ouvrir → pas de clignotement.
- **Filtre One Euro** : lisse fort quand la main est lente, peu quand elle va vite (pas de retard).
- **Rendu additif** sans test de profondeur : on additionne les épaisseurs traversées, comme les rayons X.
- **Mipmaps** pour un flou rapide ; **LUT** (table de couleurs) pour les palettes.
- **Rig de main** : chaque os a un repère (direction, normale) ; on calcule la matrice qui envoie le repère du modèle
  sur celui de la main détectée. **Chiralité** : main gauche = reflet (n → −n).
- **Maillages** : soudure des sommets, composantes connexes, ACP par os, décimation par grille.

## 5. Reste à faire
1. Tester les mains 3D et les cadres multiples **à la vraie webcam** (Chrome).
2. **Corps 3D** à partir du squelette entier NIH (3DPX-016838, déjà dans `data/models/`) : découper, alléger,
   poser sur les points de pose (cou, cage thoracique, membres).
3. Ajouter le crédit du squelette entier dans les crédits.
4. Plus tard : animations, assemblage des images Gradio en MP4, **Space Hugging Face statique** (gratuit).

## 6. Lancer
```bash
python app.py                     # version bureau (q pour quitter, f plein écran, p palette, d debug)
python app_gradio.py              # Gradio → http://127.0.0.1:7860
.venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory web   # navigateur → http://127.0.0.1:8765
```
Régénérer les assets web : `python -m web.export_assets`, `python -m web.prepare_skull`, `python -m web.prepare_hand`.

## Crédits
Crâne, main, squelette : NIH 3D Print Exchange (CC BY 4.0). Gestes : HaGRID. Détection : Google MediaPipe.
