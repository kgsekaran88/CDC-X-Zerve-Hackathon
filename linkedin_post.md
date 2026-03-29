🚀 Just wrapped up the CDCxZerve AI Hackathon — and what a ride it was!

Chennai Data Circle teamed up with Zerve AI for a health insurance claim prediction challenge, and I had the chance to dive deep into real-world imbalanced classification at scale.

📊 The Challenge:
Predict health insurance claims from 476K+ records with 50 anonymized features — with only 3.64% positive cases. The evaluation metric? PR-AUC (Precision-Recall Area Under Curve) — one of the toughest metrics where you can't just ride on class distribution.

🔍 What I Did on Zerve:
• Started with deep EDA uncovering that missing values themselves carry massive signal — some features showed 40% claim rate when missing vs 3.6% baseline (11x lift!)
• Discovered feature interaction synergies through systematic pair analysis — feature_12 was a "synergy powerhouse" amplifying every other feature it touched
• Built a multi-configuration CatBoost ensemble (4 diverse configs × multiple seeds × 5-fold CV) combined with target-encoded LightGBM
• Engineered 73 carefully crafted features: missingness indicators, high-lift interaction combos, and aggregate signals
• Used rank-based and probability blending with grid-searched ensemble weights

🎯 Key Takeaway:
More features ≠ better model. My aggressive V2 with 100+ features actually scored WORSE than the focused V3 with 73 high-signal features. Feature selection > feature creation.

💡 Zerve Experience:
Zerve's canvas-based workflow was perfect for this kind of iterative ML work. The AI agent helped me rapidly prototype different model configurations, and the DAG-based block execution meant I could re-run just the ensemble step without retraining all models. Loved the seamless Python environment — no local setup headaches.

📈 Final Result: PR-AUC of 0.067+ on a dataset where the theoretical ceiling is extremely low due to weak individual feature signals (best single feature: 0.048 PR-AUC). Every thousandth of a point was a battle.

Huge thanks to Chennai Data Circle and Zerve AI for organizing this! Competitions like these push you beyond tutorials into real problem-solving territory.

#DataScience #MachineLearning #Hackathon #ChennaiDataCircle #ZerveAI #CatBoost #LightGBM #PRAUC #HealthInsurance #AI
