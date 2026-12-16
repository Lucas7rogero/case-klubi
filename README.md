# Hábitos que viram nota

Case técnico de Analytics Engineer (estágio): análise de 1.000 alunos para descobrir quais hábitos movem a nota, e três ferramentas que transformam essa análise em decisão.

**🔗 Site ao vivo:** `https://SEU-DOMINIO` *(simulador, segmentos e alerta de risco rodando no navegador)*
**📓 Análise completa:** [`notebooks/analise.ipynb`](notebooks/analise.ipynb)

![Página de análise](docs/img/analise.png)

---

## Em 30 segundos

- **Estudo domina:** cada hora diária de estudo vale **~9,6 pontos** na nota (r = 0,83). Quem estuda até 2h tem média 47 e 91% de chance de estar abaixo de 60. Quem estuda 5h+ tem média 91.
- **Saúde mental é o 2º fator:** alta (8–10) vs. baixa (1–3) = **13 pontos** de diferença (d de Cohen = 0,83).
- **Telas puxam para baixo:** até 3h/dia de redes + streaming, média 76,8. Acima de 5h, 65,3.
- **Sono tem ponto ideal:** a média sobe até 7–8h e cai acima disso.
- **O perfil não importa:** gênero, escolaridade dos pais, trabalho, internet e dieta não têm efeito mensurável. Nesta base, o desempenho depende do que o aluno faz, não de onde ele vem.

## O que eu construí

| aplicação | quem usa | decisão que apoia |
|---|---|---|
| **Simulador "e se?"** | aluno / tutor | Ajusta 7 hábitos e vê a nota prevista e as 3 mudanças que mais rendem *a partir de onde ele está*. |
| **4 segmentos, 4 ações** | coordenação | Qual programa oferecer a cada grupo. O risco vai de 72% a 1% entre os segmentos. |
| **Alerta de risco** | tutoria | Recebe o CSV de uma turma nova e devolve a lista de quem chamar primeiro, com o motivo e a primeira ação. Exporta a lista. |

![Simulador](docs/img/simulador.png)

## Decisões que valem destacar

1. **Os 91 "ausentes" não são ausentes.** `parental_education_level` traz o texto `None` (*sem escolaridade*), que o pandas converte em `NaN` por padrão. Imputar a moda diria que 91 pais sem estudo têm ensino médio. Li o arquivo com `keep_default_na=False`: a base tem **zero** ausentes reais.
2. **A nota tem teto.** 48 alunos tiraram exatamente 100. As previsões são limitadas a 0–100, e a análise avisa que o efeito do estudo no topo está subestimado.
3. **Modelo simples ganhou.** A regressão linear (R² = 0,90, erro médio de 4 pontos, validação cruzada 5-fold) superou a random forest (R² = 0,86). A relação é linear, e cada coeficiente se explica numa frase.
4. **Não forcei clusters.** O k-means deu silhueta ≈ 0,10 para todo k de 2 a 6, ou seja, não existem grupos naturais. Segmentei pelos dois maiores fatores (estudo × saúde mental): segmentos que qualquer coordenador entende e que separam o risco de 72% a 1%.
5. **Limiar de risco em 0,35, não 0,5.** Para uma escola, deixar passar um aluno que vai mal custa mais que um alarme falso: recall de 89% com precisão de 81%.
6. **A dieta saiu do modelo.** Efeito nulo (p = 0,23) e coeficiente levemente negativo, que faria o simulador "recomendar" piorar a dieta.
7. **O simulador respeita a realidade.** As sugestões são passos realistas (1h, 2 dias, 5 p.p.), nunca saem do intervalo observado e nunca passam de 8h de sono, onde a média começa a cair.
8. **Efeito, não só p-valor.** As comparações entre grupos trazem η² e d de Cohen. Com n = 1.000, um p-valor pequeno sozinho engana.

## Como rodar

```bash
pip install -r requirements.txt

# 1. pipeline: limpeza, features, estatística, modelos, exporta JSON p/ o site (tem autochecagem)
python src/pipeline.py

# 2. site (estático)
cd site && python -m http.server 8000
# abra http://localhost:8000  ·  autoteste JS = Python: http://localhost:8000/selftest.html
```

O notebook (`notebooks/analise.ipynb`) já está salvo com as saídas. Para reexecutar, abra-o no Jupyter ou VS Code.

**Deploy:** o site é estático (HTML + JS + JSON) e não tem servidor. Na Vercel, basta importar o repositório: o `vercel.json` aponta para a pasta `site/`.

## Estrutura

```
data/        CSV original
src/         pipeline.py: toda a lógica (carga → qualidade → features → estatística → modelos → export)
notebooks/   analise.ipynb: a narrativa, passo a passo, com os gráficos
site/        index.html, app.js, style.css; data/*.json gerado pelo pipeline; selftest.html
docs/        enunciado do desafio e imagens do README
```

Os modelos são treinados em Python e exportados como coeficientes. O `app.js` reimplementa a previsão em poucas linhas, e o `selftest.html` confere que o JS reproduz o Python (diferença < 1e-13).

## Limitações

- A base parece **sintética** (dataset público; hábitos quase não se correlacionam entre si, sem outliers). As conclusões valem para ela.
- São **associações, não causalidade**. O simulador diz "alunos com esse hábito tiram, em média, tanto".
- O gênero "Outro" tem n = 42: indício, não conclusão.
- Com dados reais, o próximo passo seria validar o alerta numa turma acompanhada ao longo do tempo e medir o efeito das intervenções com um grupo de controle.
