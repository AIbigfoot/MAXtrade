"""标的识别与交易规则测试。"""
from app.core.instruments import classify_symbol, identify_instrument, t0_hint
from app.core.models import AssetType, RuleSource, Settlement


def test_classify_symbol():
    assert classify_symbol("600519") == AssetType.STOCK
    assert classify_symbol("300750") == AssetType.STOCK
    assert classify_symbol("688981") == AssetType.STOCK
    assert classify_symbol("510300") == AssetType.ETF
    assert classify_symbol("159915") == AssetType.ETF
    assert classify_symbol("513100") == AssetType.ETF


def test_stock_rules():
    info = identify_instrument("600519", "贵州茅台")
    assert info.asset_type == AssetType.STOCK
    assert info.settlement == Settlement.T1
    assert info.sell_stamp_tax_rate == 0.0005
    assert info.tick_size == 0.01
    assert info.rule_source == RuleSource.AUTO_RULE


def test_plain_etf_t1_no_tax():
    info = identify_instrument("512880", "证券ETF")
    assert info.asset_type == AssetType.ETF
    assert info.settlement == Settlement.T1
    assert info.sell_stamp_tax_rate == 0.0
    assert info.tick_size == 0.001


def test_t0_etf_categories():
    assert identify_instrument("513100", "纳指ETF").settlement == Settlement.T0
    assert identify_instrument("511260", "十年国债ETF").settlement == Settlement.T0
    assert identify_instrument("518880", "黄金ETF").settlement == Settlement.T0
    assert identify_instrument("511990", "华宝添益").settlement == Settlement.T0
    assert identify_instrument("513500", "标普500ETF").settlement == Settlement.T0
    assert identify_instrument("159941", "纳指ETF").settlement == Settlement.T0


def test_commodity_exclude_stock_index_etf():
    # 有色金属ETF跟踪股票指数，仍为T+1
    info = identify_instrument("512400", "有色金属ETF")
    assert info.settlement == Settlement.T1


def test_unknown_name_defaults_t1():
    info = identify_instrument("510300")
    assert info.settlement == Settlement.T1
    assert info.rule_source == RuleSource.UNKNOWN_DEFAULT
    assert "确认" in t0_hint(info)


def test_manual_override():
    info = identify_instrument("510300", "沪深300ETF", override_settlement=Settlement.T0)
    assert info.settlement == Settlement.T0
    assert info.rule_source == RuleSource.MANUAL_OVERRIDE
    assert "手动" in t0_hint(info)
