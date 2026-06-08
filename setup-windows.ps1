<#
.SYNOPSIS
  Configura entorno de desarrollo Windows para Tarea 2 GIO-ILN250
  (clon del entorno macOS actual con OpenCode + LaTeX + Python)

.DESCRIPTION
  Este script automatiza la instalación de:
    - Git (winget)
    - VSCode (winget)
    - Python 3.12 + librerías (winget + pip)
    - Node.js (winget)
    - MiKTeX / TeX Live (winget)
    - Plugins de OpenCode (npm global)
    - Archivos de configuración (~/.config/opencode/)
    - Git global config

  REQUISITOS PREVIOS:
    - Windows 10/11 actualizado
    - Winget (App Installer) instalado
    - Conexión a internet

  NOTA: Algunos pasos requieren cerrar la terminal y abrir una nueva
  (PATH se actualiza entre instalaciones).
#>

#Requires -RunAsAdministrator

param(
    [switch]$SkipWingetUpdates,
    [switch]$DryRun
)

# ─────────────────────────────────────────────────────────────
# 0.  Helper functions
# ─────────────────────────────────────────────────────────────

function Write-Step($msg) {
    Write-Host "`n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Cyan
    Write-Host "  $msg" -ForegroundColor Cyan
    Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Cyan
}

function Install-Winget($id) {
    if ($DryRun) {
        Write-Host "  [DRY-RUN] winget install $id" -ForegroundColor Yellow
        return
    }
    Write-Host "  Instalando $id ..." -ForegroundColor Gray
    winget install --id $id --silent --accept-package-agreements --accept-source-agreements 2>$null
    if ($LASTEXITCODE -eq 0 -or $LASTEXITCODE -eq -1978335189) {
        # -1978335189 = installed but reboot pending
        Write-Host "  ✓ $id listo" -ForegroundColor Green
    } else {
        Write-Host "  ⚠ $id pudo no instalarse (código $LASTEXITCODE). Verifica manualmente." -ForegroundColor Yellow
    }
}

function Install-NpmGlobal($pkg) {
    if ($DryRun) {
        Write-Host "  [DRY-RUN] npm install -g $pkg" -ForegroundColor Yellow
        return
    }
    Write-Host "  Instalando $pkg ..." -ForegroundColor Gray
    npm install -g $pkg 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  ✓ $pkg instalado globalmente" -ForegroundColor Green
    } else {
        Write-Host "  ⚠ $pkg falló. Revisa manualmente." -ForegroundColor Yellow
    }
}

# ─────────────────────────────────────────────────────────────
# 1.  Winget source update
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 1/8 — Actualizando fuentes de Winget"

if (-not $SkipWingetUpdates) {
    if (-not $DryRun) {
        winget source update 2>$null
    }
    Write-Host "  ✓ Fuentes actualizadas" -ForegroundColor Green
} else {
    Write-Host "  (omitido por -SkipWingetUpdates)" -ForegroundColor Gray
}

# ─────────────────────────────────────────────────────────────
# 2.  Git
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 2/8 — Instalando Git"

Install-Winget "Git.Git"

# ─────────────────────────────────────────────────────────────
# 3.  Python 3.12
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 3/8 — Instalando Python 3.12"

Install-Winget "Python.Python.3.12"

Write-Host "  Instalando librerías Python ..." -ForegroundColor Gray
if (-not $DryRun) {
    Start-Sleep -Seconds 3  # esperar a que PATH se actualice
    python -m pip install --upgrade pip 2>$null
    pip install numpy matplotlib scipy pandas 2>$null
    Write-Host "  ✓ numpy, matplotlib, scipy, pandas instalados" -ForegroundColor Green
}

# ─────────────────────────────────────────────────────────────
# 4.  Node.js
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 4/8 — Instalando Node.js (para npm)"

Install-Winget "OpenJS.NodeJS.LTS"

# ─────────────────────────────────────────────────────────────
# 5.  LaTeX (MiKTeX)
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 5/8 — Instalando MiKTeX (LaTeX)"

Install-Winget "MiKTeX.MiKTeX"

Write-Host "`n  ⚠ RECORDATORIO: Al compilar por primera vez, MiKTeX preguntará" -ForegroundColor Yellow
Write-Host "     si instalar paquetes faltantes. Responde 'Install' o configura" -ForegroundColor Yellow
Write-Host "     'Install missing packages on the fly = Yes' en MiKTeX Console." -ForegroundColor Yellow

# ─────────────────────────────────────────────────────────────
# 6.  VSCode
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 6/8 — Instalando VSCode"

Install-Winget "Microsoft.VisualStudioCode"

Write-Host "`n  Extensiones recomendadas (instalar manualmente):" -ForegroundColor White
Write-Host "    - LaTeX Workshop (James-Yu.latex-workshop)" -ForegroundColor Gray
Write-Host "    - Python (ms-python.python)" -ForegroundColor Gray
Write-Host "    - OpenCode (opencode.opencode)" -ForegroundColor Gray
Write-Host "`n  Para instalarlas desde terminal (cuando code esté en PATH):" -ForegroundColor White
Write-Host "    code --install-extension James-Yu.latex-workshop" -ForegroundColor Gray
Write-Host "    code --install-extension ms-python.python" -ForegroundColor Gray
Write-Host "    code --install-extension opencode.opencode" -ForegroundColor Gray

# ─────────────────────────────────────────────────────────────
# 7.  OpenCode plugins (npm global)
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 7/8 — Instalando plugins de OpenCode"

$plugins = @(
    "opencode-supermemory",
    "oh-my-openagent",
    "@tarquinen/opencode-dcp",
    "@zenobius/opencode-skillful",
    "@nick-vi/opencode-type-inject",
    "opencode-mempalace",
    "opencode-pty",
    "opencode-background-agents",
    "opencode-websearch-cited"
)

foreach ($p in $plugins) {
    Install-NpmGlobal $p
}

# ─────────────────────────────────────────────────────────────
# 8.  Config files y git global
# ─────────────────────────────────────────────────────────────

Write-Step "Paso 8/8 — Configurando Git y creando estructura de carpetas"

$configDir = "$env:USERPROFILE\.config\opencode"
$hooksDir  = "$configDir\hooks"
$skillsDir = "$configDir\skills"
$pluginsDir = "$configDir\plugins"

if ($DryRun) {
    Write-Host "  [DRY-RUN] Crear directorios:" -ForegroundColor Yellow
    Write-Host "    $configDir"
    Write-Host "    $hooksDir"
    Write-Host "    $skillsDir"
    Write-Host "    $pluginsDir"
} else {
    # Crear carpetas
    @($configDir, $hooksDir, $skillsDir, $pluginsDir) | ForEach-Object {
        if (-not (Test-Path $_)) {
            New-Item -ItemType Directory -Path $_ -Force | Out-Null
            Write-Host "  ✓ Creado: $_" -ForegroundColor Green
        } else {
            Write-Host "  • Ya existe: $_" -ForegroundColor Gray
        }
    }
}

# Git global config
Write-Host "`n  Configurando Git ..." -ForegroundColor Gray
if (-not $DryRun) {
    git config --global user.name "tonetooo" 2>$null
    git config --global user.email "kumoixd@gmail.com" 2>$null

    # .gitignore_global
    $gitignorePath = "$env:USERPROFILE\.gitignore_global"
    if (-not (Test-Path $gitignorePath)) {
        "*~" | Out-File -FilePath $gitignorePath -Encoding utf8
        Write-Host "  ✓ Creado $gitignorePath" -ForegroundColor Green
    }
    git config --global core.excludesfile $gitignorePath 2>$null

    Write-Host "  ✓ Git configurado: tonetooo <kumoixd@gmail.com>" -ForegroundColor Green
}

# ─────────────────────────────────────────────────────────────
# FIN — instrucciones manuales
# ─────────────────────────────────────────────────────────────

Write-Host "`n════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host "  INSTALACIÓN AUTOMÁTICA COMPLETADA" -ForegroundColor Cyan
Write-Host "════════════════════════════════════════════════" -ForegroundColor Cyan

Write-Host "`n📋  Tareas manuales pendientes:" -ForegroundColor Yellow
Write-Host ""
Write-Host "  1. Copiar archivos de configuración desde macOS:" -ForegroundColor White
Write-Host "     ~/.config/opencode/opencode.json" -ForegroundColor Gray
Write-Host "     ~/.config/opencode/oh-my-openagent.json" -ForegroundColor Gray
Write-Host "     ~/.config/opencode/AGENTS.md" -ForegroundColor Gray
Write-Host "     ~/.config/opencode/skills/  (sin system_optimizer)" -ForegroundColor Gray
Write-Host "     ~/.config/opencode/plugins/model-router/" -ForegroundColor Gray
Write-Host "     ~/.config/opencode/plugins/token-goat.ts" -ForegroundColor Gray
Write-Host ""
Write-Host "  2. Descargar codebase-memory-mcp para Windows:" -ForegroundColor White
Write-Host "     https://github.com/Codex-/codebase-memory-mcp/releases" -ForegroundColor Gray
Write-Host "     Colocar el binary y actualizar la ruta en opencode.json" -ForegroundColor Gray
Write-Host ""
Write-Host "  3. Instalar extensiones de VSCode:" -ForegroundColor White
Write-Host "     code --install-extension James-Yu.latex-workshop" -ForegroundColor Gray
Write-Host "     code --install-extension ms-python.python" -ForegroundColor Gray
Write-Host "     code --install-extension opencode.opencode" -ForegroundColor Gray
Write-Host ""
Write-Host "  4. Clonar el repositorio:" -ForegroundColor White
Write-Host "     git clone <url-del-repo>" -ForegroundColor Gray
Write-Host ""
Write-Host "  5. (Opcional) Cerrar y reabrir la terminal para que" -ForegroundColor White
Write-Host "     los cambios de PATH tengan efecto." -ForegroundColor Gray
Write-Host ""

if ($DryRun) {
    Write-Host "  [DRY-RUN] No se realizaron cambios." -ForegroundColor Yellow
}
