import sys
sys.path.insert(0, '.')
from src.fundamentals import get_fundamentals, compute_company_metrics, get_profile

for symbol in ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'INFY.NS']:
    try:
        df = get_fundamentals(symbol, period='annual', consolidated=True)
        if not df.empty:
            metrics = compute_company_metrics(symbol, period='annual', consolidated=True)
            profile = get_profile(symbol)
            print(f'[OK] {symbol} ({profile.name}): {len(df)} years, {len(metrics)} computed metrics')
            
            # Show key metric based on sector
            if profile.is_bank:
                nim = metrics.get('net_interest_margin')
                if nim and nim.value:
                    print(f'   Latest FY: {df.index[-1]}, NIM: {nim.value:.2f}%')
            else:
                rev = df.loc[df.index[-1], 'revenue'] if 'revenue' in df.columns else 'N/A'
                print(f'   Latest FY: {df.index[-1]}, Revenue: Rs{rev:,.0f} Cr')
        else:
            print(f'[FAIL] {symbol}: No data found')
    except Exception as e:
        print(f'[FAIL] {symbol}: Error - {e}')