"""acpath.py : where Assetto Corsa is installed. Set the environment variable AC_ROOT when it is not found by itself."""
import os, re
from pathlib import Path


def find():
    if os.environ.get('AC_ROOT'): return Path(os.environ['AC_ROOT'])
    steam = [Path(os.environ.get('ProgramFiles(x86)', 'C:/Program Files (x86)')) / 'Steam']
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam') as k: steam.insert(0, Path(winreg.QueryValueEx(k, 'SteamPath')[0]))
    except OSError: pass
    for s in list(steam):
        f = s / 'steamapps/libraryfolders.vdf'
        if f.exists(): steam += [Path(p.replace('\\\\', '/')) for p in re.findall(r'"path"\s+"([^"]+)"', f.read_text(encoding='utf-8', errors='replace'))]
    for s in steam:
        if (s / 'steamapps/common/assettocorsa/content').is_dir(): return s / 'steamapps/common/assettocorsa'
    return Path('C:/Program Files (x86)/Steam/steamapps/common/assettocorsa')


AC = find(); CONTENT = AC / 'content'
