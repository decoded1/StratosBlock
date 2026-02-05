import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

from .indicators.zigzag import ZigzagIndicator
from .indicators.msb_ob import MSBOBDetector, OrderBlock
from .strategy.improved_strategy import ImprovedStrategy

@dataclass
class Trade:
    type: str # 'LONG' or 'SHORT'
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    status: str = 'OPEN' # 'OPEN', 'WIN', 'LOSS'

class ActiveSetup:
    def __init__(self, ob: OrderBlock, invalidation_level: float):
        self.ob = ob
        self.invalidation_level = invalidation_level
        self.entered_zone = False
        self.is_invalid = False
        self.trend_confirmed = False

class Backtester:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.trades: List[Trade] = []
        self.active_setups: List[ActiveSetup] = []

        # Track active "Resistance/Support" OBs globally?
        # Or just use the ones detected so far that haven't been broken?
        # The Indicator deletes broken boxes.
        # We need to track them.
        self.active_bullish_obs: List[OrderBlock] = []
        self.active_bearish_obs: List[OrderBlock] = []

    def run(self):
        # 1. Calculate Indicators
        zigzag = ZigzagIndicator(length=9)
        trend, highs, lows = zigzag.calculate(self.df)

        msb_detector = MSBOBDetector(fib_factor=0.33)
        all_obs = msb_detector.detect(self.df, trend, highs, lows)

        obs_by_index = {}
        for ob in all_obs:
            if ob.creation_index not in obs_by_index:
                obs_by_index[ob.creation_index] = []
            obs_by_index[ob.creation_index].append(ob)

        active_trade: Optional[Trade] = None

        total_bars = len(self.df)

        for i in range(total_bars):
            row = self.df.iloc[i]
            current_open = row['open']
            current_high = row['high']
            current_low = row['low']
            current_close = row['close']
            current_time = row['timestamp']

            # 1. Update Global Active OBs (Broken?)
            # Bullish OB broken if Close < Bottom
            # Bearish OB broken if Close > Top

            # Use list comprehension to keep valid ones
            self.active_bullish_obs = [ob for ob in self.active_bullish_obs if current_close >= ob.bottom]
            self.active_bearish_obs = [ob for ob in self.active_bearish_obs if current_close <= ob.top]

            # 2. Check Active Trade
            if active_trade:
                if active_trade.type == 'LONG':
                    if current_low <= active_trade.stop_loss:
                        active_trade.status = 'LOSS'
                        active_trade.exit_price = active_trade.stop_loss
                        active_trade.exit_time = current_time
                        self.trades.append(active_trade)
                        active_trade = None
                    elif current_high >= active_trade.take_profit:
                        active_trade.status = 'WIN'
                        active_trade.exit_price = active_trade.take_profit
                        active_trade.exit_time = current_time
                        self.trades.append(active_trade)
                        active_trade = None

                elif active_trade.type == 'SHORT':
                    if current_high >= active_trade.stop_loss:
                        active_trade.status = 'LOSS'
                        active_trade.exit_price = active_trade.stop_loss
                        active_trade.exit_time = current_time
                        self.trades.append(active_trade)
                        active_trade = None
                    elif current_low <= active_trade.take_profit:
                        active_trade.status = 'WIN'
                        active_trade.exit_price = active_trade.take_profit
                        active_trade.exit_time = current_time
                        self.trades.append(active_trade)
                        active_trade = None

            # 3. Add New OBs (always runs, even with active trade)
            if i in obs_by_index:
                new_obs = obs_by_index[i]
                for ob in new_obs:
                    # Add to global lists
                    if ob.type == 'BULL':
                        self.active_bullish_obs.append(ob)
                    else:
                        self.active_bearish_obs.append(ob)

                    # Setup Logic (same as before)
                    valid_lows = [p for p in lows if p.index <= i]
                    valid_highs = [p for p in highs if p.index <= i]

                    invalidation_level = 0.0
                    if ob.type == 'BULL':
                        if valid_lows:
                            invalidation_level = valid_lows[-1].value # l0
                        else:
                            continue
                    else:
                        if valid_highs:
                            invalidation_level = valid_highs[-1].value # h0
                        else:
                            continue

                    self.active_setups.append(ActiveSetup(ob, invalidation_level))

            # 4. Manage Active Setups
            for setup in self.active_setups[:]:
                ob = setup.ob

                # Check Global OB validity (if it was removed from global list, remove setup too)
                if ob.type == 'BULL' and ob not in self.active_bullish_obs:
                     self.active_setups.remove(setup)
                     continue
                if ob.type == 'BEAR' and ob not in self.active_bearish_obs:
                     self.active_setups.remove(setup)
                     continue

                # Update Trend Confirmation
                if not setup.trend_confirmed:
                    is_confirmed = ImprovedStrategy.check_trend_confirmation(ob, highs, lows, i)
                    if is_confirmed:
                        setup.trend_confirmed = True

                # Update invalidation level to most recent confirmed swing
                valid_lows_now = [p for p in lows if p.confirmation_index <= i]
                valid_highs_now = [p for p in highs if p.confirmation_index <= i]

                if ob.type == 'BULL' and valid_lows_now:
                    setup.invalidation_level = valid_lows_now[-1].value
                elif ob.type == 'BEAR' and valid_highs_now:
                    setup.invalidation_level = valid_highs_now[-1].value

                # A. Check Invalidation (Structure Break) — uses close, not wick
                if ob.type == 'BULL':
                    if current_close < setup.invalidation_level:
                        self.active_setups.remove(setup)
                        continue
                elif ob.type == 'BEAR':
                    if current_close > setup.invalidation_level:
                        self.active_setups.remove(setup)
                        continue

                # B. Check Entry (Only if Trend Confirmed)
                if not setup.trend_confirmed:
                    continue

                # Check "Enter Zone"
                if not setup.entered_zone:
                    if ob.type == 'BULL':
                        if current_low <= ob.top and current_high >= ob.bottom:
                            setup.entered_zone = True
                    else:
                        if current_high >= ob.bottom and current_low <= ob.top:
                            setup.entered_zone = True

                # Check Trigger (only if no active trade)
                if setup.entered_zone and not active_trade:
                    triggered = False
                    entry_price = current_close
                    sl_price = setup.invalidation_level

                    if ob.type == 'BULL':
                        if current_close > ob.top:
                            triggered = True
                            sl_price = setup.invalidation_level * 0.9995
                            risk = entry_price - sl_price
                            tp_price = entry_price + (risk * 1.5)

                            # CLEAR PATH CHECK
                            # Check if any Bearish OB is between Entry and TP
                            # Range (Entry, TP).
                            # OB Range (Bottom, Top).
                            # If OB Bottom < TP and OB Top > Entry?
                            # Specifically, if the Bearish OB blocks the path up.
                            # Usually checking if OB overlaps with path.
                            is_blocked = False
                            for bear_ob in self.active_bearish_obs:
                                # If Bearish OB is ABOVE Entry (obviously)
                                if bear_ob.bottom > entry_price:
                                    # And Bearish OB is BELOW TP
                                    if bear_ob.bottom < tp_price:
                                        is_blocked = True
                                        break

                            if not is_blocked:
                                active_trade = Trade('LONG', entry_price, sl_price, tp_price, current_time)
                            else:
                                triggered = False # Blocked

                    elif ob.type == 'BEAR':
                        if current_close < ob.bottom:
                            triggered = True
                            sl_price = setup.invalidation_level * 1.0005
                            risk = sl_price - entry_price
                            tp_price = entry_price - (risk * 1.5)

                            # CLEAR PATH CHECK
                            # Check if any Bullish OB is between Entry and TP
                            # Path Down. Entry -> TP.
                            # Bullish OB is Support.
                            is_blocked = False
                            for bull_ob in self.active_bullish_obs:
                                # If Bullish OB is BELOW Entry
                                if bull_ob.top < entry_price:
                                    # And Bullish OB is ABOVE TP
                                    if bull_ob.top > tp_price:
                                        is_blocked = True
                                        break

                            if not is_blocked:
                                active_trade = Trade('SHORT', entry_price, sl_price, tp_price, current_time)
                            else:
                                triggered = False

                    if triggered:
                        self.active_setups.remove(setup)
                        break

    def get_stats(self):
        # ... (same) ...
        if not self.trades:
            return {'total_trades': 0, 'win_rate': 0.0, 'profit_factor': 0.0, 'wins': 0, 'losses': 0}
        df_trades = pd.DataFrame([t.__dict__ for t in self.trades])
        wins = df_trades[df_trades['status'] == 'WIN']
        losses = df_trades[df_trades['status'] == 'LOSS']
        win_rate = len(wins) / len(df_trades) if len(df_trades) > 0 else 0
        gross_win_r = len(wins) * 1.5
        gross_loss_r = len(losses) * 1.0
        profit_factor = gross_win_r / gross_loss_r if gross_loss_r > 0 else float('inf')
        return {'total_trades': len(df_trades), 'win_rate': win_rate, 'profit_factor': profit_factor, 'wins': len(wins), 'losses': len(losses)}
