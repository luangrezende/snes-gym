-- Ponte EmuHawk <-> snes_gym (protocolo em src/snes_gym/bridge/protocol.py).
-- Só controla a porta do jogador da IA; as outras ficam com quem as estiver usando.
-- Se o Python não responder dentro do timeout, o frame anda com o controle da IA neutro: nunca repete a última ação.

local PROTO = 3
-- Mesma ordem de SNES_BUTTONS em game.py: o bit i da máscara é o botão i.
local BUTTONS = { "Up", "Down", "Left", "Right", "B", "A", "Y", "X", "L", "R", "Select", "Start" }

local function cfg(key, default)
  local v = userdata.get(key)
  if v == nil then return default end
  return v
end

local player = tonumber(cfg("player", 1))
local timeout_ms = tonumber(cfg("timeout_ms", 5000))
local running = true

-- Com o argumento controller, joypad.set percorre só os botões daquela porta; sem ele, mexeria nas outras.
local function apply(mask)
  local t = {}
  for i, name in ipairs(BUTTONS) do
    t[name] = (math.floor(mask / 2 ^ (i - 1)) % 2) == 1
  end
  joypad.set(t, player)
end

local function release()
  apply(0)
end

local function lagged()
  if emu.islagged() then return 1 end
  return 0
end

local function send(msg)
  comm.socketServerSend(msg)
end

local READERS = {
  u8 = function(a, d) return memory.read_u8(a, d) end,
  s8 = function(a, d) return memory.read_s8(a, d) end,
  u16le = function(a, d) return memory.read_u16_le(a, d) end,
  s16le = function(a, d) return memory.read_s16_le(a, d) end,
  u32le = function(a, d) return memory.read_u32_le(a, d) end,
  u16 = function(a, d) return memory.read_u16_be(a, d) end,
  s16 = function(a, d) return memory.read_s16_be(a, d) end,
  u32 = function(a, d) return memory.read_u32_be(a, d) end,
  s32 = function(a, d) return memory.read_s32_be(a, d) end,
}

local handlers = {}

function handlers.STEP(id, args)
  local mask, rep, want = tonumber(args[1]), tonumber(args[2]), tonumber(args[3])
  if not (mask and rep and want) or rep < 1 or rep > 16 then
    send("ERR " .. id .. " STEP inválido")
    return
  end
  for _ = 1, rep do
    apply(mask)
    emu.frameadvance()
  end
  local bytes = 0
  if want == 1 then bytes = comm.mmfScreenshot() end
  send(string.format("OK %d %d %d %d", id, emu.framecount(), lagged(), bytes))
end

function handlers.LOAD(id, args)
  release()
  if savestate.load(args[1], true) then
    send(string.format("OK %d %d %d %d", id, emu.framecount(), 0, comm.mmfScreenshot()))
  else
    send("ERR " .. id .. " savestate não carregou")
  end
end

function handlers.SAVE(id, args)
  savestate.save(args[1], true)
  send("VAL " .. id .. " ok")
end

-- domínio:endereço:tipo por campo, a partir de args[first]; nil e o campo ruim se algum não vale.
local function parse_fields(args, first)
  local fields = {}
  for i = first, #args do
    local domain, addr, kind = string.match(args[i], "^([^:]+):(%d+):(%w+)$")
    local reader = READERS[kind or ""]
    if not (reader and addr) then return nil, args[i] end
    fields[#fields + 1] = { reader, tonumber(addr), domain }
  end
  return fields
end

local function read_fields(fields)
  local out = {}
  for i, f in ipairs(fields) do out[i] = tostring(f[1](f[2], f[3])) end
  return out
end

-- Somente leitura: domínio:endereço:tipo por campo, um valor por campo na resposta.
function handlers.READ(id, args)
  local fields, bad = parse_fields(args, 1)
  if not fields then
    send("ERR " .. id .. " READ inválido: " .. bad)
    return
  end
  send("VAL " .. id .. " " .. table.concat(read_fields(fields), " "))
end

-- Passo inteiro num pedido: trechos (máscara, quadros), depois a RAM e a tela do mesmo quadro final.
-- Tudo é conferido antes do primeiro quadro: pedido inválido não anda o jogo.
function handlers.RUN(id, args)
  local want, n = tonumber(args[1]), tonumber(args[2])
  if not (want and n) or n < 1 or n > 16 or #args < 2 + 2 * n then
    send("ERR " .. id .. " RUN inválido")
    return
  end
  local segments = {}
  for k = 1, n do
    local mask, rep = tonumber(args[1 + 2 * k]), tonumber(args[2 + 2 * k])
    if not (mask and rep) or rep < 1 or rep > 16 then
      send("ERR " .. id .. " RUN trecho inválido")
      return
    end
    segments[k] = { mask, rep }
  end
  local fields, bad = parse_fields(args, 3 + 2 * n)
  if not fields then
    send("ERR " .. id .. " RUN campo inválido: " .. bad)
    return
  end
  for _, seg in ipairs(segments) do
    for _ = 1, seg[2] do
      apply(seg[1])
      emu.frameadvance()
    end
  end
  local values = read_fields(fields)
  local bytes = 0
  if want == 1 then bytes = comm.mmfScreenshot() end
  local head = string.format("RUN %d %d %d %d", id, emu.framecount(), lagged(), bytes)
  if #values > 0 then head = head .. " " .. table.concat(values, " ") end
  send(head)
end

-- Somente leitura, em hex: é o que a busca de endereços usa; nunca entra na decisão da IA.
function handlers.DUMP(id, args)
  local domain, addr, len = args[1], tonumber(args[2]), tonumber(args[3])
  if not (domain and addr and len) or len < 1 or len > 0x10000 then
    send("ERR " .. id .. " DUMP inválido")
    return
  end
  local bytes = memory.read_bytes_as_array(addr, len, domain)
  local out = {}
  for i = 1, #bytes do out[i] = string.format("%02x", bytes[i]) end
  send("VAL " .. id .. " " .. table.concat(out))
end

-- client.speedmode passa pelo clique do menu: com Ctrl apertado no PC naquele instante, o BizHawk grava a velocidade
-- alternativa e a normal fica em 100%. O limitador relê SpeedPercent do config a cada quadro.
function handlers.SPEED(id, args)
  local percent = math.tointeger(tonumber(args[1]))
  if not percent or percent < 1 or percent > 6400 then
    send("ERR " .. id .. " SPEED inválido")
    return
  end
  local config = client.getconfig()
  config.SpeedPercent = percent
  send("VAL " .. id .. " " .. string.format("%d", config.SpeedPercent))
end

function handlers.QUIT(id)
  release()
  send("VAL " .. id .. " bye")
  running = false
end

event.onexit(release)
-- O BizHawk entrega valor numérico do --userdata como número: 1 == "1" é falso em Lua.
client.SetSoundOn(tostring(cfg("sound", "0")) == "1")

local function token(v)
  if v == nil or v == "" then return "none" end
  return (string.gsub(tostring(v), "%s", "_"))
end

send(string.format("HELLO %d %d %s %s %d", PROTO, player, token(emu.getsystemid()),
  token(gameinfo.getromhash()), emu.framecount()))
-- O socket só existe depois do primeiro envio; o timeout tem que vir depois dele.
comm.socketServerSetTimeout(timeout_ms)

while running do
  local msg = comm.socketServerResponse()
  if msg == nil or msg == "" then
    release()
    emu.frameadvance()
  else
    local parts = {}
    for p in string.gmatch(msg, "%S+") do parts[#parts + 1] = p end
    local op, id = parts[1], parts[2] or "0"
    local args = {}
    for i = 3, #parts do args[#args + 1] = parts[i] end
    local h = handlers[op]
    if h then h(id, args) else send("ERR " .. id .. " operação desconhecida " .. tostring(op)) end
  end
end
release()
emu.frameadvance()
