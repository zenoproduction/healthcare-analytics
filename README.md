# Healthcare Analytics – IT/EN

## IT
**Healthcare Analytics – ML in ambito clinico**  
Questa repository raccoglie notebook e mini-app per esplorare tecniche di Machine Learning applicate a dataset sanitari pubblici (diabete, malattie cardiache, rischio ictus).  
**Non è un dispositivo medico** e non sostituisce il parere clinico.

### Contenuti
- notebooks/01_diabetes_risk.ipynb – classificazione rischio diabete
- notebooks/02_heart_disease_classification.ipynb – interpretabilità con SHAP
- notebooks/03_stroke_risk_exploration.ipynb – sbilanciamento classi e fairness
- apps/stroke_risk_streamlit/ – mini-app Streamlit di esempio

### Avvio rapido
```bash
make install
make data
make run-stroke
```

## EN
**Healthcare Analytics – ML for clinical datasets**  
This repo hosts notebooks and a small Streamlit app exploring ML on public healthcare datasets.  
**Not a medical device** and **not for clinical use**.

### Contents
- notebooks/01_diabetes_risk.ipynb – diabetes risk (LogReg vs XGBoost)
- notebooks/02_heart_disease_classification.ipynb – SHAP interpretability
- notebooks/03_stroke_risk_exploration.ipynb – class imbalance & fairness
- apps/stroke_risk_streamlit/ – sample Streamlit app

### Quick start
```bash
make install && make data && make run-stroke
```

### Esempi di output

**Curva ROC – rischio diabete**
![ROC Diabetes](assets/screenshots/diabetes_roc.png)

**SHAP – malattie cardiache**
![SHAP Heart](assets/screenshots/heart_shap.png)

**Curva PR – rischio ictus**
![PR Stroke](assets/screenshots/stroke_pr_curve.png)
