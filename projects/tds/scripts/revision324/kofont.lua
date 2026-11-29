-- (TDS R324 copy of projects/benchmark/scripts/kofont.lua; also maps the Korean middle dot U+00B7.)
-- Minimal Korean font support for LuaLaTeX without luaotfload/luatexko:
-- load a TrueType font with LuaTeX's built-in fontloader and move Hangul/CJK glyphs onto it.
local kofont = {}
local paths = {regular = 'HANBatang.ttf', bold = 'HANBatangB.ttf'}
local raw, cache = {}, {}
local function loadraw(kind)
  if not raw[kind] then
    local f = assert(fontloader.open(kpse.find_file(paths[kind]) or paths[kind]))
    raw[kind] = fontloader.to_table(f); fontloader.close(f)
  end
  return raw[kind]
end
local function define(kind, size)
  local key = kind .. ':' .. size
  if cache[key] then return cache[key] end
  local r = loadraw(kind); local s = size / r.units_per_em
  local chars = {}
  for u, gi in pairs(r.map.map) do
    local g = r.glyphs[gi]
    if g and (u >= 0x1100 or u == 0xB7) then
      local bb = g.boundingbox or {0, 0, 0, 0}
      chars[u] = {index = gi, width = (g.width or r.units_per_em) * s,
                  height = math.max(bb[4] or 0, 0) * s, depth = math.max(-(bb[2] or 0), 0) * s}
    end
  end
  local path = kpse.find_file(paths[kind]) or paths[kind]
  local id = font.define({name = r.fontname .. '@' .. size, fullname = r.fontname, psname = r.fontname,
    filename = path, format = 'truetype', type = 'real', embedding = 'subset', encodingbytes = 2, size = size,
    characters = chars, cidinfo = {registry = 'Adobe', ordering = 'Identity', supplement = 0},
    parameters = {slant = 0, space = size / 4, space_stretch = size / 8, space_shrink = size / 12,
                  x_height = size * 0.45, quad = size, extra_space = 0}})
  cache[key] = id
  return id
end
local function is_ko(c)
  return c == 0xB7 or (c >= 0xAC00 and c <= 0xD7A3) or (c >= 0x1100 and c <= 0x11FF) or (c >= 0x3130 and c <= 0x318F)
      or (c >= 0x3000 and c <= 0x303F) or (c >= 0xFF00 and c <= 0xFFEF) or (c >= 0x2E80 and c <= 0x9FFF)
end
local GLYPH = node.id('glyph')
local function swap(head)
  for n in node.traverse_id(GLYPH, head) do
    if is_ko(n.char) then
      local f = font.getfont(n.font)
      local bold = f and f.name and (f.name:find('bx') or f.name:find('bold') or f.name:find('[-_]b%d')) and 'bold' or 'regular'
      n.font = define(bold, (f and f.size) or tex.sp('10pt'))
    end
  end
  return head
end
luatexbase.add_to_callback('pre_linebreak_filter', swap, 'kofont.swap')
luatexbase.add_to_callback('hpack_filter', swap, 'kofont.swap')
luatexbase.add_to_callback('vpack_filter', swap, 'kofont.swap')
return kofont
