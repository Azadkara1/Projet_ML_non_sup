Contexte du Projet :
Ce projet a été réalisé dans le cadre du cours d'ML. 
L'objectif est d'utiliser des algorithmes d'apprentissage non supervisé (comme K-Means ou DBSCAN) pour effectuer la segmentation d'images. 
Concrètement, l'IA analyse chaque pixel de l'image et les regroupe par similarité de couleur (clustering) pour simplifier ou détourer l'image sans intervention humaine. 

Fonctionnement de l'App Streamlit : 
L'application Web offre une interface simple et interactive pour tester ces algorithmes :
Drag & Drop : L'utilisateur glisse une image (JPG/PNG) directement dans l'interface pour la charger. 
Paramétrage : Un menu permet de choisir le modèle (K-Means, DBSCAN, Minibatch) et d'ajuster les réglages (nombre de clusters K et ACP) via des curseurs et coche. 
Résultat : L'image segmentée s'affiche instantanément à côté de l'originale, avec des options pour voir la répartition des couleurs en 3D et télécharger le résultat final. 
--> Un lien vers une vidéo de démonstration de l'application est disponible pour visualiser ces fonctionnalités en action.
