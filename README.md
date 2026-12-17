# Hábitos e desempenho estudantil

Case para a vaga de estágio em Analytics Engineer da Klubi. Analisei uma base de 1.000 alunos para entender quais hábitos se relacionam com a nota do exame, e montei um simulador que mostra quais mudanças de hábito trariam mais pontos para cada aluno.

- Site com a análise e o simulador: https://www.elosedu.com (também em https://case-klubi-site.vercel.app)
- Notebook com o passo a passo: [notebooks/analise.ipynb](notebooks/analise.ipynb)

![Página de análise](docs/img/analise.png)

## Principais resultados

- Horas de estudo é o que mais pesa. Cada hora por dia vale perto de 9,6 pontos (r = 0,83). Quem estuda até 2h tem média 47, e quem estuda 5h ou mais tem média 91.
- Saúde mental vem em segundo. Entre quem se dá nota alta (8 a 10) e baixa (1 a 3), a diferença é de 13 pontos (d de Cohen = 0,83).
- Tempo de tela pesa contra. Até 3h por dia de redes + streaming, a média é 76,8. Acima de 5h, cai para 65,3.
- No sono, a média sobe até 7 a 8h por noite e cai um pouco acima disso.
- Gênero, escolaridade dos pais, trabalho, internet e dieta não mostraram efeito na nota.

## Simulador

O aluno (ou um tutor) ajusta 7 hábitos e vê a nota prevista e as três mudanças que mais somariam pontos a partir daquele ponto. Para quem estuda pouco, a primeira sugestão costuma ser estudar 1h a mais. Para quem já estuda bastante, saúde mental e exercício aparecem antes.

![Simulador](docs/img/simulador.png)

O modelo é uma regressão linear treinada na base do case. No teste (20% dos alunos, separados antes do treino) o R² foi 0,90 e o erro médio, 4 pontos. Uma random forest ficou pior (R² 0,86), então fiquei com a regressão, que também é mais fácil de explicar.

## Decisões que tomei

- A coluna de escolaridade dos pais tem 91 valores `None`. Não são dados faltando: `None` quer dizer "sem escolaridade". O pandas lê esse texto como vazio por padrão, então li o CSV com `keep_default_na=False`. Com isso a base ficou sem nenhum valor faltando.
- 48 alunos tiraram 100, ou seja, a nota tem teto. As previsões ficam limitadas entre 0 e 100.
- Tirei a dieta do modelo do simulador. Ela não teve efeito (p = 0,23) e o coeficiente saiu levemente negativo, o que faria o simulador sugerir piorar a dieta.
- As sugestões do simulador são mudanças pequenas e nunca saem dos valores que existem na base. O sono para em 8h, porque acima disso a média cai.
- Nas comparações entre grupos, olhei o tamanho do efeito (η² e d de Cohen) e não só o p-valor, já que com 1.000 alunos até diferenças pequenas dão p baixo.

## Como rodar

```bash
pip install -r requirements.txt

# gera os dados do site a partir do CSV
python src/pipeline.py

# sobe o site localmente
cd site
python -m http.server 8000
```

Depois é só abrir http://localhost:8000. Em http://localhost:8000/selftest.html tem um teste que confere se a conta feita em JavaScript bate com a do Python.

O notebook já está salvo com os resultados. Para rodar de novo, abra no Jupyter ou no VS Code.

O site é estático (HTML, JS e os JSON gerados pelo pipeline). Na Vercel, usei a pasta `site` como Root Directory, com o preset "Other" e sem build.

Sobre o endereço: elosedu.com é o domínio de um app meu. Usei o www.elosedu.com só para hospedar este case. O app continua em elosedu.com, sem relação com este projeto.

## Estrutura

```
data/        CSV original do case
src/         pipeline.py: leitura, qualidade, variáveis novas, estatística, modelo e exportação
notebooks/   analise.ipynb: a análise comentada, com os gráficos
site/        index.html, app.js, style.css e data/*.json (gerados pelo pipeline)
docs/        enunciado do desafio e imagens deste README
```

## Limitações

- A base parece sintética: os hábitos quase não se correlacionam entre si e não há outliers. Os resultados valem para ela.
- São correlações, não causa. O simulador mostra quanto tiram, em média, alunos com aqueles hábitos.
- O grupo de gênero "Other" tem 42 alunos, pouco para conclusões firmes.
- Com dados reais, o próximo passo seria acompanhar uma turma ao longo do tempo para ver se mudar os hábitos muda mesmo a nota.
