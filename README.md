Predição de Chance de Loot Raro (RPG/MMORPG)

Conteúdo do projeto:
- dataset_synthetic.csv   : dataset sintético com features e target (drop_chance_pct)
- gen_dataset.py          : script para gerar dataset sintético
- train_models.py         : treina RandomForest + GradientBoosting + VotingRegressor, salva artifacts.pkl
- api.py                  : Flask API para fazer predições (usa artifacts.pkl)
- index.html              : frontend simples para testar a API
- requirements.txt        : dependências

Como usar (local):
1. Criar ambiente virtual e instalar dependências:
   python -m venv venv
   source venv/bin/activate   # Windows: venv\\Scripts\\activate
   pip install -r requirements.txt

2. Gerar dataset (opcional, já incluído):
   python gen_dataset.py

3. Treinar modelos e salvar artefatos:
   python train_models.py
   -> Isso criará artifacts.pkl

4. Rodar API:
   python api.py
   Acesse http://127.0.0.1:5000/predict com POST JSON ou abra index.html e use a interface.

Formato do JSON para predição (exemplo):
{
  'features': {
    'player_level': 35,
    'avg_damage': 160,
    'dungeon_time_min': 45,
    'luck': 0.25,
    'weapon_type': 'sword'
  }
}
