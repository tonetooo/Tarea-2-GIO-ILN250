# Prompt para OpenCode en Windows

Copia TODO este texto y pégalo como un solo mensaje en OpenCode en tu PC con Windows.
OpenCode ejecutará cada paso automáticamente.

---

Configura mi entorno de desarrollo Windows para que sea idéntico al macOS Sisyphus.
La carpeta `migracion-windows/` está en el escritorio y contiene todos los archivos necesarios.

## FASE 1 — Instalar software base

1. Verifica que PowerShell se ejecute como Administrador:
   ```
   $isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
   if (-not $isAdmin) { Write-Host "ABRE PowerShell como ADMINISTRADOR y vuelve a ejecutar este prompt" }
   ```

2. Ejecuta el script de instalación automática:
   ```
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
   & "$env:USERPROFILE\Desktop\migracion-windows\setup-windows.ps1"
   ```
   Esto instala: Git, Python 3.12, Node.js LTS, MiKTeX, VSCode.
   Al terminar, CIERRA PowerShell y abre una NUEVA terminal para que PATH se actualice.

3. En la nueva terminal PowerShell (como Administrador), instala las extensiones de VSCode:
   ```
   code --install-extension James-Yu.latex-workshop
   code --install-extension ms-python.python
   code --install-extension opencode.opencode
   ```

## FASE 2 — Copiar configuración de OpenCode

4. Copia TODAS las carpetas de configuración:
   ```
   $src = "$env:USERPROFILE\Desktop\migracion-windows\opencode-config"
   $dst = "$env:USERPROFILE\.config\opencode"
   Copy-Item -Path "$src\*" -Destination $dst -Recurse -Force
   ```
   Esto copia: opencode.json, oh-my-openagent.json, AGENTS.md, skills/, plugins/, hooks/

5. Verifica que la carpeta `$env:USERPROFILE\.config\opencode\plugins\model-router\index.js` existe.

6. Verifica que la carpeta `$env:USERPROFILE\.config\opencode\skills\codebase_explorer\SKILL.md` existe.

## FASE 3 — Instalar codebase-memory-mcp

7. Descarga codebase-memory-mcp para Windows:
   ```
   $url = "https://github.com/Codex-/codebase-memory-mcp/releases/latest/download/codebase-memory-mcp-windows-amd64.exe"
   $outDir = "$env:USERPROFILE\.local\bin"
   New-Item -ItemType Directory -Path $outDir -Force | Out-Null
   $outFile = "$outDir\codebase-memory-mcp.exe"
   Invoke-WebRequest -Uri $url -OutFile $outFile
   ```

8. Verifica que el archivo existe y es ejecutable:
   ```
   if (Test-Path $outFile) { Write-Host "✓ codebase-memory-mcp.exe descargado" } else { Write-Host "✗ FALLA: descarga manual necesaria" }
   ```

9. Actualiza la ruta en opencode.json (reemplaza %USERPROFILE% con la ruta real):
   ```
   $configFile = "$env:USERPROFILE\.config\opencode\opencode.json"
   $content = Get-Content $configFile -Raw
   $content = $content.Replace('%USERPROFILE%', $env:USERPROFILE.Replace('\', '\\'))
   Set-Content -Path $configFile -Value $content
   ```

## FASE 4 — Clonar repositorio y workspace

10. Clona el repositorio:
    ```
    cd "$env:USERPROFILE\Desktop"
    git clone <URL_DEL_REPOSITORIO> Tarea-2-GIO-ILN250
    ```
    ⚠ REEMPLAZA `<URL_DEL_REPOSITORIO>` con la URL real del repo.

11. Copia la configuración de VSCode al workspace:
    ```
    $wsSrc = "$env:USERPROFILE\Desktop\migracion-windows\vscode-workspace\settings.json"
    $wsDst = "$env:USERPROFILE\Desktop\Tarea-2-GIO-ILN250\.vscode\settings.json"
    New-Item -ItemType Directory -Path "$env:USERPROFILE\Desktop\Tarea-2-GIO-ILN250\.vscode" -Force | Out-Null
    Copy-Item -Path $wsSrc -Destination $wsDst -Force
    ```

## FASE 5 — Compilar LaTeX y verificar Python

12. Abre el proyecto en VSCode:
    ```
    code "$env:USERPROFILE\Desktop\Tarea-2-GIO-ILN250"
    ```

13. Compila informe.tex desde terminal para verificar LaTeX:
    ```
    cd "$env:USERPROFILE\Desktop\Tarea-2-GIO-ILN250"
    pdflatex -interaction=nonstopmode -halt-on-error informe.tex
    pdflatex -interaction=nonstopmode -halt-on-error informe.tex
    ```
    Si hay paquetes faltantes, MiKTeX preguntará si instalarlos — responde YES.

14. Verifica que los scripts Python funcionan:
    ```
    cd "$env:USERPROFILE\Desktop\Tarea-2-GIO-ILN250"
    python src/peaks_analysis.py
    python src/run_gb.py
    python src/run_nrb.py
    python src/run_pgb.py
    python src/run_pnrb.py
    python src/run_comparison.py
    python src/run_sensitivity.py
    ```

## FASE 6 — Verificación final

15. Confirma que todos los PDFs se generaron:
    ```
    dir figuras\*.pdf
    ```
    Deberían aparecer: peaks_plot.pdf, trayectoria_gb.pdf, trayectoria_nrb.pdf,
    trayectoria_pgb.pdf, trayectoria_pnrb.pdf, comparacion.pdf, sensibilidad.pdf

16. Confirma la configuración de Git:
    ```
    git config --global user.name
    # debe mostrar: tonetooo
    git config --global user.email
    # debe mostrar: kumoixd@gmail.com
    ```

## CRITERIO DE ÉXITO

El entorno está listo cuando:
- [ ] OpenCode se abre en VSCode con plugins cargados (14 plugins activos)
- [ ] `codebase-memory-mcp` está funcionando (MCP server conectado)
- [ ] `informe.tex` compila sin errores → genera 12 páginas
- [ ] Todos los scripts Python corren sin error
- [ ] Los 7 PDFs están en `figuras/`
- [ ] Git configurado como tonetooo/kumoixd@gmail.com
