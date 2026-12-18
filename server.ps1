param([switch]$Cpu)
$backend = if ($Cpu) { "cpu" } else { "vulkan" }
$layers = if ($Cpu) { 0 } else { 99 }
& ".local\$backend\llama-server.exe" -m .local/qwen.gguf -ngl $layers -c 4096 -np 1 --no-webui --host 127.0.0.1 --port 8091 --cache-ram 0
