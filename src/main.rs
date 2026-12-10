use axum::{
    Json, Router,
    extract::Path,
    http::{
        HeaderMap, StatusCode,
        header::{CONTENT_TYPE, HOST},
    },
    response::Html,
    routing::{delete, get, post},
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    process::Stdio,
    sync::Mutex,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{io::AsyncWriteExt, process::Command};

type Erro = (StatusCode, String);
type Resposta = Result<Json<Value>, Erro>;

/// Serializa leitura-modificação-escrita do servers.json.
static CADASTRO: Mutex<()> = Mutex::new(());

/// Instala o executor no servidor (recebido pelo stdin) e valida com um `list`.
const INSTALAR: &str = "set -e; \
command -v python3 >/dev/null 2>&1 || { echo 'python3: not found' >&2; exit 127; }; \
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 3)' \
  || { echo 'O servidor precisa de Python 3.10 ou mais novo.' >&2; exit 3; }; \
mkdir -p ~/mlx_lab; t=$(mktemp ~/mlx_lab/.executor.XXXXXX); trap 'rm -f \"$t\"' EXIT; cat > \"$t\"; python3 -c 'import sys; compile(open(sys.argv[1]).read(), sys.argv[1], \"exec\")' \"$t\"; mv \"$t\" ~/mlx_lab/executor.py; \
echo '{\"action\":\"list\"}' | python3 ~/mlx_lab/executor.py";
const EXECUTOR_REMOTO: &str = "python3 ~/mlx_lab/executor.py";

fn ruim(msg: impl Into<String>) -> Erro {
    (StatusCode::BAD_REQUEST, msg.into())
}

/// Só aceita chamadas do próprio painel: cabeçalho próprio (bloqueia formulários de
/// outros sites) e Host local (bloqueia DNS rebinding).
fn proteger(h: &HeaderMap) -> Result<(), Erro> {
    let host = h.get(HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
    let nome = host.rsplit_once(':').map_or(host, |(n, _)| n);
    if !h.contains_key("x-mlx-lab") || !matches!(nome, "127.0.0.1" | "localhost") {
        return Err((StatusCode::FORBIDDEN, "Requisição inválida".into()));
    }
    Ok(())
}

fn pasta_pessoal() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}

fn pasta_lab() -> PathBuf {
    std::env::var_os("MLX_LAB_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| pasta_pessoal().join(".mlx-lab"))
}

fn expandir(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(resto) => pasta_pessoal().join(resto),
        None => PathBuf::from(p),
    }
}

fn ler_servidores() -> Vec<Value> {
    std::fs::read(pasta_lab().join("servers.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn gravar_servidores(lista: &[Value]) -> Result<(), Erro> {
    let falha = |e: std::io::Error| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    let dir = pasta_lab();
    std::fs::create_dir_all(&dir).map_err(falha)?;
    let tmp = dir.join(".servers.json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(lista).unwrap()).map_err(falha)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600)).map_err(falha)?;
    }
    std::fs::rename(tmp, dir.join("servers.json")).map_err(falha)
}

/// Host, alias ou usuário: sem espaços, sem começar com '-' (não vira opção do ssh).
fn token_ok(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 253
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// Aliases do ~/.ssh/config, oferecidos como sugestão no formulário.
fn aliases_ssh() -> Vec<String> {
    let texto = std::fs::read_to_string(pasta_pessoal().join(".ssh/config")).unwrap_or_default();
    let mut out: Vec<String> = Vec::new();
    for linha in texto.lines() {
        let mut partes = linha.split_whitespace();
        if partes
            .next()
            .is_some_and(|p| p.eq_ignore_ascii_case("host"))
        {
            for a in partes {
                if token_ok(a) && !out.iter().any(|x| x == a) {
                    out.push(a.to_string());
                }
            }
        }
    }
    out
}

fn validar(corpo: &Value) -> Result<Value, Erro> {
    let campo = |k: &str| {
        corpo
            .get(k)
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string()
    };
    let nome = campo("name");
    if nome.is_empty() || nome.chars().count() > 60 {
        return Err(ruim("Dê ao servidor um nome de até 60 caracteres."));
    }
    let host = campo("host");
    if !token_ok(&host) {
        return Err(ruim(
            "Endereço inválido. Use IP, domínio ou um alias do ~/.ssh/config.",
        ));
    }
    let usuario = campo("user");
    if !usuario.is_empty() && !token_ok(&usuario) {
        return Err(ruim("Usuário inválido."));
    }
    let porta = corpo
        .get("port")
        .and_then(|p| {
            p.as_u64()
                .or_else(|| p.as_str().and_then(|s| s.trim().parse().ok()))
        })
        .unwrap_or(22);
    if !(1..=65535).contains(&porta) {
        return Err(ruim("A porta deve ficar entre 1 e 65535."));
    }
    let chave = campo("key");
    if !chave.is_empty() {
        let p = expandir(&chave);
        if !p.is_absolute() || !p.is_file() {
            return Err(ruim(format!(
                "Chave não encontrada neste computador: {chave}"
            )));
        }
    }
    Ok(json!({"name": nome, "host": host, "user": usuario, "port": porta, "key": chave}))
}

/// Monta o ssh. Só autenticação por chave (BatchMode): nunca pede senha.
/// A conexão é reaproveitada por 60 s para o painel não abrir uma a cada 2 s.
fn ssh(s: &Value, primeiro_contato: bool, remoto: &str) -> Command {
    let mut c = Command::new("ssh");
    c.args([
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=15",
    ]);
    c.args(["-o", "ControlMaster=auto", "-o", "ControlPersist=60"]);
    c.arg("-o")
        .arg(format!("ControlPath={}/ssh-%C", pasta_lab().display()));
    if primeiro_contato {
        // Aceita a identidade de um servidor novo; recusa se ela MUDAR depois.
        c.args(["-o", "StrictHostKeyChecking=accept-new"]);
    }
    let porta = s["port"].as_u64().unwrap_or(22);
    if porta != 22 {
        c.arg("-p").arg(porta.to_string());
    }
    let chave = s["key"].as_str().unwrap_or("");
    if !chave.is_empty() {
        c.arg("-i")
            .arg(expandir(chave))
            .args(["-o", "IdentitiesOnly=yes"]);
    }
    let usuario = s["user"].as_str().unwrap_or("");
    if !usuario.is_empty() {
        c.arg("-l").arg(usuario);
    }
    c.arg("--")
        .arg(s["host"].as_str().unwrap_or(""))
        .arg(remoto);
    c
}

fn explicar(stderr: &str) -> String {
    let e = stderr.trim();
    let dica = if e.contains("Permission denied") {
        "O servidor recusou a autenticação. Use uma chave SSH autorizada nele (o painel não usa senha)."
    } else if e.contains("Could not resolve hostname") {
        "Endereço não encontrado. Confira o host ou o alias do ~/.ssh/config."
    } else if [
        "timed out",
        "Connection refused",
        "No route to host",
        "Network is unreachable",
    ]
    .iter()
    .any(|t| e.contains(t))
    {
        "Não foi possível conectar. Confira endereço, porta e se o servidor aceita SSH."
    } else if e.contains("IDENTIFICATION HAS CHANGED") || e.contains("Host key verification failed")
    {
        "A identidade do servidor não confere com ~/.ssh/known_hosts. Verifique o servidor antes de continuar."
    } else if e.contains("python3") && e.contains("not found") {
        "Python 3 não encontrado no servidor."
    } else {
        ""
    };
    let ultima = e
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with("Warning: Permanently added"))
        .last()
        .unwrap_or("Falha ao executar o comando.");
    if dica.is_empty() {
        ultima.to_string()
    } else {
        format!("{dica}\n{ultima}")
    }
}

async fn executar(mut cmd: Command, entrada: &[u8], segundos: u64) -> Result<Value, Erro> {
    let falha = |e: std::io::Error| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    let mut filho = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(falha)?;
    if let Some(mut stdin) = filho.stdin.take() {
        // Se o ssh cair antes de ler, o erro útil vem no stderr logo abaixo.
        let _ = stdin.write_all(entrada).await;
    }
    let saida = if segundos == 0 {
        filho.wait_with_output().await.map_err(falha)?
    } else {
        tokio::time::timeout(Duration::from_secs(segundos), filho.wait_with_output())
            .await
            .map_err(|_| {
                (
                    StatusCode::GATEWAY_TIMEOUT,
                    format!("Sem resposta em {segundos} s."),
                )
            })?
            .map_err(falha)?
    };
    if !saida.status.success() {
        return Err((
            StatusCode::BAD_GATEWAY,
            explicar(&String::from_utf8_lossy(&saida.stderr)),
        ));
    }
    serde_json::from_slice(&saida.stdout).map_err(|_| {
        (
            StatusCode::BAD_GATEWAY,
            "Resposta inválida do executor.".into(),
        )
    })
}

fn caminho_executor() -> String {
    std::env::var("MLX_LAB_EXECUTOR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/executor.py").to_string())
}

async fn api(Path(maquina): Path<String>, h: HeaderMap, Json(corpo): Json<Value>) -> Resposta {
    proteger(&h)?;
    let entrada = corpo.to_string();
    let cmd = if maquina == "local" {
        let mut c = Command::new("python3");
        c.arg(caminho_executor());
        c
    } else {
        let s = ler_servidores()
            .into_iter()
            .find(|s| s["id"] == maquina)
            .ok_or((
                StatusCode::NOT_FOUND,
                "Servidor não cadastrado.".to_string(),
            ))?;
        ssh(&s, false, EXECUTOR_REMOTO)
    };
    let timeout = if corpo["action"] == "create" {
        0
    } else if corpo["action"] == "generate" {
        300
    } else {
        45
    };
    Ok(Json(executar(cmd, entrada.as_bytes(), timeout).await?))
}

/// O painel nativo roda na sessão gráfica local e devolve apenas o diretório escolhido.
async fn escolher_pasta(h: HeaderMap, corpo: Option<Json<Value>>) -> Resposta {
    proteger(&h)?;
    if !cfg!(target_os = "macos") {
        return Err(ruim("Informe o caminho da pasta neste executor."));
    }
    let inicial = corpo
        .as_ref()
        .and_then(|Json(v)| v.get("path").and_then(Value::as_str))
        .map(PathBuf::from)
        .filter(|p| p.is_absolute() && p.is_dir());
    let script = r#"ObjC.import('AppKit');
function run(argv) {
    const app = $.NSApplication.sharedApplication;
    app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
    const panel = $.NSOpenPanel.openPanel;
    panel.canChooseFiles = false;
    panel.canChooseDirectories = true;
    panel.canCreateDirectories = true;
    panel.allowsMultipleSelection = false;
    panel.prompt = 'Escolher pasta';
    if (argv.length) panel.directoryURL = $.NSURL.fileURLWithPath(argv[0]);
    app.activateIgnoringOtherApps(true);
    return panel.runModal === $.NSModalResponseOK ? ObjC.unwrap(panel.URL.path) : '';
}"#;
    let mut cmd = Command::new("/usr/bin/osascript");
    cmd.args(["-l", "JavaScript", "-e", script]);
    if let Some(p) = inicial {
        cmd.arg(p);
    }
    let output = cmd
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|e| ruim(e.to_string()))?;
    if !output.status.success() {
        return Err(ruim("Não foi possível abrir o seletor de pastas do macOS."));
    }
    let result = String::from_utf8(output.stdout).map_err(|e| ruim(e.to_string()))?;
    Ok(Json(
        json!({"path": result.strip_suffix('\n').unwrap_or(&result)}),
    ))
}

async fn listar(h: HeaderMap) -> Resposta {
    proteger(&h)?;
    Ok(Json(
        json!({"servers": ler_servidores(), "suggestions": aliases_ssh()}),
    ))
}

/// Testa a conexão, instala o executor e só então salva (novo ou edição).
async fn salvar(h: HeaderMap, Json(corpo): Json<Value>) -> Resposta {
    proteger(&h)?;
    let mut s = validar(&corpo)?;
    let codigo = std::fs::read(caminho_executor())
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let _ = std::fs::create_dir_all(pasta_lab());
    let info = executar(ssh(&s, true, INSTALAR), &codigo, 60).await?;
    if let Some(e) = info.get("error") {
        return Err((
            StatusCode::BAD_GATEWAY,
            e.as_str().unwrap_or("Erro no executor").into(),
        ));
    }
    let agora = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    s["info"] = json!({"host": info["host"], "system": info["system"], "python": info["python"],
                       "checked": agora.as_secs()});

    let _trava = CADASTRO.lock().unwrap();
    let mut lista = ler_servidores();
    let id = corpo.get("id").and_then(Value::as_str).unwrap_or("");
    match lista.iter_mut().find(|x| !id.is_empty() && x["id"] == id) {
        Some(existente) => {
            s["id"] = json!(id);
            *existente = s.clone();
        }
        None => {
            s["id"] = json!(format!("s{:x}", agora.as_nanos()));
            lista.push(s.clone());
        }
    }
    gravar_servidores(&lista)?;
    Ok(Json(json!({"server": s})))
}

async fn remover(Path(id): Path<String>, h: HeaderMap) -> Resposta {
    proteger(&h)?;
    let _trava = CADASTRO.lock().unwrap();
    let mut lista = ler_servidores();
    let antes = lista.len();
    lista.retain(|s| s["id"] != id);
    if lista.len() == antes {
        return Err((StatusCode::NOT_FOUND, "Servidor não cadastrado.".into()));
    }
    gravar_servidores(&lista)?;
    Ok(Json(json!({"ok": true})))
}

#[tokio::main]
async fn main() {
    let app = Router::new()
        .route("/", get(async || Html(include_str!("../web/index.html"))))
        .route(
            "/studio.css",
            get(async || {
                (
                    [(CONTENT_TYPE, "text/css; charset=utf-8")],
                    include_str!("../web/studio.css"),
                )
            }),
        )
        .route(
            "/studio.js",
            get(async || {
                (
                    [(CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("../web/studio.js"),
                )
            }),
        )
        .route("/vendor/markdown-it.min.js", get(async || (
            [(CONTENT_TYPE, "text/javascript; charset=utf-8")],
            include_str!("../web/vendor/markdown-it.min.js"),
        )))
        .route("/local/folder-picker", post(escolher_pasta))
        .route("/servers", get(listar).post(salvar))
        .route("/servers/{id}", delete(remover))
        .route("/api/{machine}", post(api))
        .layer(axum::extract::DefaultBodyLimit::max(8 * 1024 * 1024));
    let port: u16 = std::env::var("MLX_LAB_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8787);
    let address = format!("127.0.0.1:{port}");
    let socket = tokio::net::TcpListener::bind(&address)
        .await
        .unwrap_or_else(|_| panic!("Porta {port} indisponível"));
    println!("MLX Lab em http://{address}");
    axum::serve(socket, app).await.unwrap();
}
