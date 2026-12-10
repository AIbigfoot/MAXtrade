"""标的识别与交易规则。

规则要点：
- 个股（60/68/00/30/8/4/92开头）T+1，卖出印花税 0.05%，最小报价 0.01 元。
- ETF（沪 5xxxxx、深 15xxxx）免印花税，最小报价 0.001 元。
- 跨境/债券/商品/货币 ETF 支持 T+0 当日回转，依据基金名称关键词判定；
  名称缺失或含糊时保守默认 T+1，并标记 UNKNOWN_DEFAULT，UI 需提示用户确认。
- 手动覆盖优先于一切自动规则。
"""
from __future__ import annotations

from .models import AssetType, InstrumentInfo, RuleSource, Settlement

# T+0 ETF 名称关键词（基于交易所当日回转交易规则：跨境、债券、商品、货币四类）
_T0_KEYWORDS = {
    "cross_border": [
        "纳指", "纳斯达克", "标普", "道琼斯", "道琼", "日经", "东证", "德国", "法国",
        "恒生", "H股", "港股", "中概", "中国互联网", "海外", "QDII", "亚太", "全球",
        "美国", "欧洲", "沙特", "东南亚", "中韩", "中韩半导体", "越南", "印度", "日本",
        "恒生科技", "恒生医疗", "恒生医药", "恒生消费", "港股通", "沪港深", "深港通",
    ],
    "bond": [
        "国债", "政金债", "国开债", "进出债", "农发债", "信用债", "城投债", "可转债",
        "公司债", "地方债", "短融", "债券", "金融债", "利率债", "十年债", "五年债",
    ],
    "commodity": [
        "黄金", "白银", "豆粕", "能源化工", "原油", "饲料豆粕",
    ],
    "money": [
        "货币", "银华日利", "华宝添益", "添富快线", "保证金", "理财金", "现金添富",
        "交易货币", "场内货币", "快线", "添益",
    ],
}

# 商品类易混淆：跟踪股票指数的"有色/煤炭/能源"等行业ETF仍是 T+1，不在关键词中
_T0_EXCLUDE = ["有色金属", "煤炭", "钢铁", "稀土"]


def classify_symbol(symbol: str) -> AssetType:
    """按代码段区分个股与ETF。无法识别时按个股处理（更保守的费率与报价单位）。"""
    s = symbol.strip().split(".")[0]  # 兼容 sh.510300 / 510300.SH 形式在 datafeed 层已归一
    if s.startswith(("51", "52", "55", "56", "58", "15")) and len(s) == 6:
        # 沪 51/52/55/56/58 基金，深 15 基金
        if s.startswith("15") and s[2] not in "9":
            # 150xxx/151xxx/152xxx 等为分级/老基金，仍按基金处理
            pass
        return AssetType.ETF
    return AssetType.STOCK


def _match_t0_category(name: str) -> str | None:
    for kw in _T0_EXCLUDE:
        if kw in name:
            return None
    for category, keywords in _T0_KEYWORDS.items():
        for kw in keywords:
            if kw in name:
                return category
    return None


def identify_instrument(
    symbol: str,
    name: str = "",
    override_settlement: Settlement | None = None,
    commission_rate: float = 0.00025,
    min_commission: float = 5.0,
) -> InstrumentInfo:
    """生成标的规则信息。override_settlement 手动覆盖优先。"""
    asset_type = classify_symbol(symbol)
    if asset_type == AssetType.STOCK:
        info = InstrumentInfo(
            symbol=symbol, name=name, asset_type=asset_type,
            settlement=Settlement.T1, lot_size=100, tick_size=0.01,
            commission_rate=commission_rate, min_commission=min_commission,
            sell_stamp_tax_rate=0.0005, rule_source=RuleSource.AUTO_RULE,
        )
    else:
        category = _match_t0_category(name) if name else None
        if category is not None:
            settlement = Settlement.T0
            rule_source = RuleSource.AUTO_RULE
        else:
            # 普通股票型ETF为T+1；名称缺失无法判定时同样保守默认T+1
            settlement = Settlement.T1
            rule_source = RuleSource.AUTO_RULE if name else RuleSource.UNKNOWN_DEFAULT
        info = InstrumentInfo(
            symbol=symbol, name=name, asset_type=asset_type,
            settlement=settlement, lot_size=100, tick_size=0.001,
            commission_rate=commission_rate, min_commission=min_commission,
            sell_stamp_tax_rate=0.0, rule_source=rule_source,
        )
    if override_settlement is not None and override_settlement != info.settlement:
        info = InstrumentInfo(
            symbol=info.symbol, name=info.name, asset_type=info.asset_type,
            settlement=override_settlement, lot_size=info.lot_size,
            tick_size=info.tick_size, commission_rate=info.commission_rate,
            min_commission=info.min_commission,
            sell_stamp_tax_rate=info.sell_stamp_tax_rate,
            rule_source=RuleSource.MANUAL_OVERRIDE, rule_version=info.rule_version,
        )
    return info


def t0_hint(info: InstrumentInfo) -> str:
    """UI 展示用的规则说明。"""
    if info.rule_source == RuleSource.MANUAL_OVERRIDE:
        return f"{info.settlement.value}（手动覆盖）"
    if info.rule_source == RuleSource.UNKNOWN_DEFAULT:
        return "T+1（名称缺失无法判定是否T+0，已保守默认，请确认）"
    if info.asset_type == AssetType.STOCK:
        return "T+1（个股），卖出印花税0.05%"
    if info.settlement == Settlement.T0:
        return "T+0（跨境/债券/商品/货币类ETF，按名称自动判定，请核对）"
    return "T+1（股票型ETF）"
