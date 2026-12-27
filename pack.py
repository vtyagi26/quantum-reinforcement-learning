from pathlib import Path
p=Path(__file__).parent
html=(p/'index.html').read_text()
for name in ['engine.js','app.js']:
 html=html.replace('<script src="'+name+'"></script>','<script>'+(p/name).read_text()+'</script>')
html=html.replace('<link rel="stylesheet" href="style.css">','<style>'+(p/'style.css').read_text()+'</style>')
(p/'QRL-Lab.html').write_text(html)
