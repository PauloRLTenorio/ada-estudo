# Progresso salvo na nuvem (login com Google + Firestore)

Recurso **opcional**: quem entra com o Google tem as paradas concluídas e o cartão em que parou salvos; quem não entra usa o app normalmente, sem nada gravado (nem no navegador).

## Como funciona

| Peça | O que faz |
|---|---|
| `st.login()` (nativo do Streamlit) | Login com Google (OpenID Connect). Fornece o `sub` (identificador do usuário no Google). |
| `core/progresso.py` | Carrega/salva a lista de paradas concluídas. Tudo é tolerante a falhas: sem configuração ou com o banco fora do ar, o app segue só com a sessão. |
| Firestore (Firebase) | Coleção `progresso`, um documento por pessoa. O servidor do app acessa com uma **conta de serviço**. |
| `firestore.rules` | **Nega** todo acesso direto de navegador/app. Só a conta de serviço (servidor) lê e escreve. |

**O que é guardado:** `feitas` (lista de ids de paradas concluídas), `posicao` (para cada parada, o número do último cartão visto) e `atualizado` (data). O id do documento é um HMAC-SHA256 do `sub` do Google com o `cookie_secret` do app: **sem nome, e-mail nem foto**, e sem como voltar ao e-mail.

**Apagar:** na barra lateral, *Privacidade e dados* → *Apagar meus dados* remove o documento.

## Configuração (uma vez)

1. **Firebase:** projeto próprio, Firestore em *produção* (regras travadas), região `southamerica-east1`, **sem** Google Analytics.
2. **Google Auth Platform:** tela de consentimento *Externo*; cliente OAuth tipo *Aplicativo da Web* com os URIs de redirecionamento
   `https://<app>.streamlit.app/oauth2callback` e `http://localhost:8501/oauth2callback`.
3. **Publicar a tela de consentimento** (status *Em produção*): sem isso só "usuários de teste" conseguem entrar. Com os escopos básicos (`openid`, e-mail e perfil) não há verificação do Google.
4. **Chave da conta de serviço:** Firebase > Configurações do projeto > Contas de serviço > *Gerar nova chave privada* (baixa um `.json`).
5. **Montar os segredos** no seu computador (nada é impresso na tela):

   ```bash
   .venv/bin/python scripts/gerar_segredos.py ~/Downloads/<arquivo-da-chave>.json
   ```

   Ele pede o ID e o segredo do cliente OAuth, grava `.streamlit/secrets.toml` (teste local; ignorado pelo git) e copia o texto de produção para a área de transferência.
6. **Colar no Streamlit Cloud:** app > Settings > Secrets > colar > Save. O app reinicia sozinho.
7. **Apagar o `.json` da chave** baixada (é uma credencial).

O modelo (sem chaves) está em `.streamlit/secrets.toml.example`. **Nunca** coloque chaves no repositório: o validador (`scripts/validar.py`) barra chaves privadas e segredos de cliente.

## Testar

```bash
python -m pytest tests/test_progresso.py -q     # banco de mentira: login, salvar, retornar, apagar, falhas, privacidade
```

Local com login real: com `.streamlit/secrets.toml` criado pelo script, rode `streamlit run app.py` e use *Entrar com o Google*.

## Custos e limites

Plano gratuito do Firestore: 50 mil leituras e 20 mil gravações por dia. O app lê uma vez por sessão e grava só ao concluir uma parada nova. Backups agendados exigiriam o plano pago e **não** são usados.

## Rodízio de chaves

Se uma chave vazar: gere outra (Firebase > Contas de serviço), apague a antiga, rode de novo `gerar_segredos.py` e cole os novos segredos. Para o segredo do cliente OAuth: Google Auth Platform > Clientes > *Adicionar segredo*.
