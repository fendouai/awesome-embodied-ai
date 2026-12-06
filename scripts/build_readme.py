#!/usr/bin/env python3
"""Build flat bilingual directories from a public-field snapshot or read-only BotsTest DB.

Refresh: python3 scripts/build_readme.py --database ../botstest/db.sqlite3
Offline: python3 scripts/build_readme.py
"""
import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import sqlite3
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'data/catalog.json'
CATEGORIES = {'components': ('Core components', '核心部件'), 'hardware': ('Hardware', '硬件'), 'software': ('Software', '软件'), 'models': ('AI models', 'AI 模型'), 'companies': ('Companies', '公司'), 'products': ('Products', '产品'), 'datasets': ('Datasets', '数据集'), 'benchmarks': ('Benchmarks', '基准评测'), 'research': ('Research & learning', '研究与学习')}
FORMS = {'humanoid': ('Humanoid', '人形'), 'quadruped': ('Quadruped', '四足'), 'articulated': ('Articulated', '多关节机械臂'), 'wheeled': ('Wheeled', '轮式'), 'scara': ('SCARA', 'SCARA'), 'delta': ('Delta', 'Delta'), 'other': ('Other', '其他'), '': ('Unspecified', '未注明')}
COUNTRIES = dict(zip('CN DK KR CH JP DE IT TW ES US GB SE IL NO HK CA FR VN TR IN MY RU LK'.split(), '中国 丹麦 韩国 瑞士 日本 德国 意大利 中国台湾 西班牙 美国 英国 瑞典 以色列 挪威 中国香港 加拿大 法国 越南 土耳其 印度 马来西亚 俄罗斯 斯里兰卡'.split()))

def cell(value):
    return str(value or '').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('|', '&#124;').replace('\n', ' ').replace('\r', ' ').replace('[', '&#91;').replace(']', '&#93;')

def link(label, url):
    if urlsplit(url or '').scheme not in ('https', 'http'):
        return '—'
    return f'[{cell(label)}](<{quote(url, safe=":/?=&%#@+;,_~.-") }>)'

def read_database(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    def rows(sql):
        return [dict(r) for r in db.execute(sql)]
    result = {
        'snapshot_date': date.today().isoformat(),
        'source': 'BotsTest local SQLite database',
        'policy': 'Published robot models; all manufacturer records; published and editorially approved resource listings. Public fields only.',
        'models': rows('SELECT p.id,p.name,p.slug,p.official_url,p.morphology,s.name AS series,m.id AS maker_id FROM directory_robotproduct p JOIN directory_robotseries s ON p.series_id=s.id JOIN directory_robotmanufacturer m ON s.manufacturer_id=m.id WHERE p.published=1 ORDER BY m.name COLLATE NOCASE,p.name COLLATE NOCASE,p.id'),
        'companies': rows('SELECT id,name,slug,website,country FROM directory_robotmanufacturer ORDER BY name COLLATE NOCASE,id'),
        'websites': rows("SELECT l.id,l.name,l.slug,l.website,c.slug AS category FROM directory_listing l JOIN directory_category c ON l.category_id=c.id WHERE l.published=1 AND l.editorial_review_status='approved' ORDER BY c.position,l.name COLLATE NOCASE,l.id"),
    }
    db.close()
    return result

def render(data, zh=False):
    i = int(zh)
    makers = {r['id']: r for r in data['companies']}
    counts = Counter(r['maker_id'] for r in data['models'])
    base = 'https://botstest.com' + ('/zh' if zh else '')
    n = [len(data[k]) for k in ('models', 'companies', 'websites')]
    lines = ['# Awesome Embodied AI', '', '[English](README.md) · [简体中文](README.zh-CN.md)', '']
    if zh:
        lines += ['基于 **BotsTest 本地数据库**的具身智能目录。全部条目直接展示在下方三个平级板块中。', '', f'数据快照：**{data["snapshot_date"]}** · **{n[0]:,}** 个机器人型号 · **{n[1]:,}** 家机器人公司 · **{n[2]:,}** 条机器人网站资源。', '', '收录口径：已发布机器人型号、数据库中的全部厂商（含暂无已发布型号的记录）、已发布且审核通过的网站资源。型号数不包含独立配置；网站资源包含开发工具、模型、数据集等，不等于去重域名数。国家/地区沿用上游记录，空值标为未注明。', '', '以下是本地 BotsTest 页面的实际截图，非官网产品照片；截图中的报价与数量仅反映截图时的页面。名称保留官方写法。']
    else:
        lines += ['An embodied AI directory built from the **local BotsTest database**. Every entry appears directly in the three flat sections below.', '', f'Snapshot: **{data["snapshot_date"]}** · **{n[0]:,}** robot models · **{n[1]:,}** robotics companies · **{n[2]:,}** robotics website resources.', '', 'Scope: published robot models, all manufacturer records (including those with no published models), and published, editorially approved resources. Model counts exclude individual configurations; website resources include tools, AI models and datasets, and are not unique domain counts. Country/region codes follow the upstream records; missing values remain unspecified.', '', 'Images are actual screenshots of local BotsTest pages, not official product photographs. Prices and counts in screenshots reflect the captured page only. Official names are preserved.']
    sections = [('Robot models', '机器人列表', 'robot-models', '/robots/'), ('Robot companies', '机器人公司列表', 'robot-companies', '/robots/manufacturers/'), ('Maker Websites', '机器人网址列表', 'maker-websites', '/resources/')]
    for index, (en, cn, image_name, path) in enumerate(sections):
        title = f'{cn} · {en}' if zh else en
        lines += ['', f'## {title}', '', f'[![{title}](assets/screenshots/{image_name}-{"zh" if zh else "en"}.png)]({base}{path})', '', (f'共 **{n[index]:,}** 条。' if zh else f'**{n[index]:,}** entries.'), '']
        if index == 0:
            lines += ['| 型号 / 官网 | 厂商 | 系列 | 形态 |' if zh else '| Model / website | Maker | Series | Form |', '| --- | --- | --- | --- |']
            for r in data['models']:
                maker = makers[r['maker_id']]
                lines.append('| ' + ' | '.join([link(r['name'], r['official_url'] or f'{base}/robots/{r["slug"]}/'), cell(maker['name']), cell('待审核系列归属' if zh and r['series'] == 'Catalog identities awaiting series review' else r['series']), cell(FORMS.get(r['morphology'], (r['morphology'], r['morphology']))[i])]) + ' |')
        elif index == 1:
            lines += ['| 公司 / 官网 | 国家/地区 | 已发布型号数 |' if zh else '| Company / website | Country/region | Published models |', '| --- | --- | --- |']
            for r in data['companies']:
                country = COUNTRIES.get(r['country'], r['country']) if zh else r['country']
                lines.append('| ' + ' | '.join([link(r['name'], r['website'] or f'{base}/robots/manufacturers/{r["slug"]}/'), cell(country) or ('未注明' if zh else 'Unspecified'), str(counts[r['id']])]) + ' |')
        else:
            lines += ['| 网站 / 资源（点击访问） | 分类 |' if zh else '| Website / resource (click to visit) | Category |', '| --- | --- |']
            for r in data['websites']:
                lines.append('| ' + ' | '.join([link(r['name'], r['website']), cell(CATEGORIES.get(r['category'], (r['category'], r['category']))[i])]) + ' |')
    if zh:
        lines += ['', '---', '', '来源：[BotsTest](https://botstest.com/)。本仓库只导出公开目录字段；未包含用户、报价审核、内部记录或数据库文件。原始资料和截图中的品牌、图片权利归各自权利人所有。', '', '维护：`python3 scripts/build_readme.py --database ../botstest/db.sqlite3`；离线重建：`python3 scripts/build_readme.py`。公开数据快照见 [data/catalog.json](data/catalog.json)，截图来源及拍摄时间见 [截图记录](assets/screenshots/manifest.json)。截图需另行重新拍摄，数据重建不会更新图片。']
    else:
        lines += ['', '---', '', 'Source: [BotsTest](https://botstest.com/). Only public directory fields are exported; user data, quote reviews, internal records and the database file are excluded. Brands and imagery within source pages and screenshots belong to their respective rights holders.', '', 'Refresh: `python3 scripts/build_readme.py --database ../botstest/db.sqlite3`. Offline rebuild: `python3 scripts/build_readme.py`. See the [public data snapshot](data/catalog.json) and [screenshot provenance](assets/screenshots/manifest.json). Screenshots must be recaptured separately; rebuilding data does not refresh images.']
    return '\n'.join(lines) + '\n'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path)
    args = parser.parse_args()
    data = read_database(args.database) if args.database else json.loads(SNAPSHOT.read_text())
    # Render before writing so malformed input cannot leave one edition updated.
    editions = [(ROOT / name, render(data, zh)) for name, zh in [('README.md', False), ('README.zh-CN.md', True)]]
    if args.database:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    for path, content in editions:
        path.write_text(content)
    print(', '.join(f'{key}: {len(data[key])}' for key in ('models', 'companies', 'websites')))

if __name__ == '__main__':
    main()
