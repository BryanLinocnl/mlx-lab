# Como contribuir

Obrigado por propor melhorias! O projeto aceita sugestões via issues e pull requests. O mantenedor decide se cada alteração será incorporada.

1. Abra uma issue para discutir alterações maiores.
2. Faça um fork, clone sua cópia e crie uma branch descritiva (ex.: `fix/live-training-chart`).
3. Altere apenas o necessário, preserve compatibilidade de datasets e checkpoints e adicione testes de regressão.
4. Rode `cargo build --locked`, `python3 -m unittest discover -s tests -v` e `node --check web/studio.js`.
5. Abra um pull request para `main`, explique problema, solução, evidência de testes e eventuais limitações.
6. Aguarde a revisão do mantenedor; ele pode solicitar mudanças, aprovar e mesclar, ou fechar a proposta.

Não inclua dados pessoais, chaves, catálogos, configurações privadas, checkpoints, datasets de terceiros sem autorização, ou arquivos grandes gerados. Não execute código gerado ou dados não confiáveis fora de um ambiente isolado. Informe dependências e respeite suas licenças. A publicação do repositório não equivale à concessão de uma licença aberta geral.

Para relatar um problema de segurança, prefira comunicação privada com o mantenedor, sem publicar detalhes sensíveis.
