# 🚀 ClusterAI Segmentation Studio

**ClusterAI Segmentation Studio** est une application web premium et complète pour la segmentation non supervisée de clients. En combinant un design moderne (React/Tailwind) avec une science des données puissante (FastAPI/Scikit-learn), elle permet aux utilisateurs de transformer des données transactionnelles brutes en segments marketing activables.

![Aperçu du Projet](file:///C:/Users/CHABN/.gemini/antigravity/brain/8a289dad-a2ca-4a97-8637-6e566c26f6f0/french_rfm_verification_1773470931457.webp)

## ✨ Fonctionnalités Principales

- **🌐 Traduction Française Complète** : Interface, messages backend et rapports entièrement localisés.
- **📈 Moteur de Caractéristiques RFM** : Calculez automatiquement la Récence, la Fréquence et le Montant à partir de fichiers CSV transactionnels.
- **🧹 Module de Prétraitement des Données** : Outils avancés incluant la détection d'anomalies (IQR), la gestion des valeurs manquantes (Moyenne/Médiane) et la normalisation (Standard/MinMax).
- **🤖 Clustering Non Supervisé** : Identification intelligente des segments via K-Means et PCA.
- **📊 Tableaux de Bord Interactifs** : Matrice RFM triable, graphiques de distribution et dispersion PCA avec profils de segments.
- **💾 Historique des Analyses** : Suivez et comparez vos précédentes sessions de segmentation.

## 🛠️ Stack Technique

- **Frontend** : React 18, Vite, TailwindCSS, Framer Motion, Recharts, Lucide Icons.
- **Backend** : Python 3.10+, FastAPI, Pandas, NumPy, Scikit-learn.
- **Visualisation 3D** : Intégration de Three.js pour un arrière-plan immersif.
- **Base de Données** : Supabase (PostgreSQL) pour l'historique des analyses.

## 🚀 Démarrage Rapide

### 1. Configuration du Backend
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn api:app --reload --port 8000
```

### 2. Configuration du Frontend
```bash
cd frontend
npm install
npm run dev
```

L'application sera disponible sur `http://localhost:5173`.

---

*Développé avec ❤️ pour l'Analyse Avancée des Clients.*
