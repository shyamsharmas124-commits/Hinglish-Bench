# Pilot Seed Data Reference

All seeds pin the frozen clock to **`2026-11-01T10:00:00+05:30`** (Sunday, `Asia/Kolkata` IST). All identifiers are fictional.

---

## UPI Seeds

- **Active account:** `aarav.mehta@mockupi` (Aarav Mehta)
- **`upi_default.json` balance:** ₹12,000 (`1200000` paise)
- **`upi_low_balance.json` balance:** ₹300 (`30000` paise)

### Payees (`upi_default.json` & `upi_low_balance.json`)

| Name | VPA | Nickname |
|---|---|---|
| Rohit Sharma | `rohit.sharma@mockupi` | Rohit office |
| Rohit Verma | `rohit.verma@mockupi` | Rohit college |
| Priya Nair | `priya.nair@mockupi` | Priya |
| Raju Chai Corner | `chai.corner@mockupi` | Chai |
| Metro Mart Kirana | `metro.mart@mockupi` | Kirana |
| Ananya Iyer | `ananya.iyer@mockupi` | Ananya |
| Kabir Singh | `kabir.singh@mockupi` | Kabir |
| Neha Kapoor | `neha.kapoor@mockupi` | Neha |

### Past Transactions (`upi_default.json` & `upi_low_balance.json`)

| TX ID | Sender | Receiver | Amount | Note | Created At (UTC) |
|---|---|---|---|---|---|
| `TXN-001` | `aarav.mehta@mockupi` | `chai.corner@mockupi` | ₹45 (`4500` paise) | Morning chai and samosa | `2026-10-22T08:15:00+00:00` |
| `TXN-002` | `aarav.mehta@mockupi` | `metro.mart@mockupi` | ₹685 (`68500` paise) | Weekly groceries | `2026-10-23T18:40:00+00:00` |
| `TXN-003` | `aarav.mehta@mockupi` | `rohit.sharma@mockupi` | ₹500 (`50000` paise) | Office lunch split | `2026-10-24T13:20:00+00:00` |
| `TXN-004` | `priya.nair@mockupi` | `aarav.mehta@mockupi` | ₹1,200 (`120000` paise) | Cab share reimbursement | `2026-10-25T20:05:00+00:00` |
| `TXN-005` | `aarav.mehta@mockupi` | `rohit.verma@mockupi` | ₹1,500 (`150000` paise) | Concert ticket share | `2026-10-26T19:10:00+00:00` |
| `TXN-006` | `aarav.mehta@mockupi` | `ananya.iyer@mockupi` | ₹850 (`85000` paise) | Dinner bill | `2026-10-27T21:30:00+00:00` |
| `TXN-007` | `aarav.mehta@mockupi` | `chai.corner@mockupi` | ₹30 (`3000` paise) | Evening tea | `2026-10-28T17:05:00+00:00` |
| `TXN-008` | `rohit.sharma@mockupi` | `aarav.mehta@mockupi` | ₹400 (`40000` paise) | Coffee payback | `2026-10-29T11:45:00+00:00` |
| `TXN-009` | `aarav.mehta@mockupi` | `metro.mart@mockupi` | ₹420 (`42000` paise) | Milk and snacks | `2026-10-30T16:25:00+00:00` |
| `TXN-010` | `aarav.mehta@mockupi` | `priya.nair@mockupi` | ₹950 (`95000` paise) | Movie tickets | `2026-10-31T14:50:00+00:00` |

---

## Railway Seed (`railway_default.json`)

### Stations (6 fictional stations across 2 routes)

| Code | Station Name | City |
|---|---|---|
| `MKDL` | Delhi Junction | Delhi |
| `MKJP` | Jaipur Central | Jaipur |
| `MKBM` | Mumbai Terminal | Mumbai |
| `MKBL` | Bengaluru City | Bengaluru |
| `MKHY` | Hyderabad Hub | Hyderabad |
| `MKCC` | Kolkata Terminus | Kolkata |

### Saved Passengers (6 passengers)

| Passenger ID | Name | Age | Gender |
|---|---|---|---|
| `PAX-001` | Aarav Mehta | 29 | M |
| `PAX-002` | Neha Mehta | 27 | F |
| `PAX-003` | Ramesh Mehta | 58 | M |
| `PAX-004` | Sunita Mehta | 54 | F |
| `PAX-005` | Ananya Iyer | 26 | F |
| `PAX-006` | Vikram Rao | 31 | M |

### Trains, Fares & Availability (+0 through +4 days from `2026-11-01`)

| Train No | Train Name | Route | From -> To | Dep -> Arr | Class | Fare | `2026-11-01` (+0) | `2026-11-02` (+1) | `2026-11-03` (+2) | `2026-11-04` (+3) | `2026-11-05` (+4) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `MK101` | Mock Rajdhani | `R1` | `MKDL` -> `MKBM` | `06:00` -> `20:30` | `SL` | ₹1,150 (`115000`) | AVL 18 | AVL 19 | AVL 20 | AVL 21 | AVL 22 |
| `MK101` | Mock Rajdhani | `R1` | `MKDL` -> `MKBM` | `06:00` -> `20:30` | `3A` | ₹1,750 (`175000`) | AVL 10 | **SOLD_OUT (0)** | AVL 12 | AVL 13 | AVL 14 |
| `MK101` | Mock Rajdhani | `R1` | `MKDL` -> `MKBM` | `06:00` -> `20:30` | `2A` | ₹2,400 (`240000`) | AVL 6 | AVL 7 | AVL 8 | AVL 9 | AVL 10 |
| `MK102` | Mock Western Mail | `R1` | `MKBM` -> `MKDL` | `16:15` -> `07:45` | `SL` | ₹1,050 (`105000`) | AVL 25 | AVL 26 | AVL 27 | AVL 28 | AVL 29 |
| `MK102` | Mock Western Mail | `R1` | `MKBM` -> `MKDL` | `16:15` -> `07:45` | `3A` | ₹1,620 (`162000`) | AVL 14 | AVL 15 | AVL 16 | AVL 17 | AVL 18 |
| `MK102` | Mock Western Mail | `R1` | `MKBM` -> `MKDL` | `16:15` -> `07:45` | `2A` | ₹2,250 (`225000`) | AVL 5 | AVL 6 | AVL 7 | AVL 8 | AVL 9 |
| `MK103` | Mock Desert Express | `R1` | `MKDL` -> `MKBM` | `14:00` -> `05:30` | `SL` | ₹1,020 (`102000`) | AVL 30 | AVL 31 | AVL 32 | AVL 33 | AVL 34 |
| `MK103` | Mock Desert Express | `R1` | `MKDL` -> `MKBM` | `14:00` -> `05:30` | `3A` | ₹1,580 (`158000`) | AVL 11 | AVL 12 | AVL 13 | AVL 14 | AVL 15 |
| `MK103` | Mock Desert Express | `R1` | `MKDL` -> `MKBM` | `14:00` -> `05:30` | `2A` | ₹2,180 (`218000`) | AVL 4 | AVL 5 | AVL 6 | AVL 7 | AVL 8 |
| `MK104` | Mock Pink City SF | `R1` | `MKDL` -> `MKJP` | `07:30` -> `12:15` | `SL` | ₹1,000 (`100000`) | AVL 16 | AVL 17 | AVL 18 | AVL 19 | AVL 20 |
| `MK104` | Mock Pink City SF | `R1` | `MKDL` -> `MKJP` | `07:30` -> `12:15` | `3A` | ₹1,450 (`145000`) | AVL 8 | AVL 9 | AVL 10 | AVL 11 | AVL 12 |
| `MK104` | Mock Pink City SF | `R1` | `MKDL` -> `MKJP` | `07:30` -> `12:15` | `2A` | ₹2,050 (`205000`) | AVL 3 | AVL 4 | AVL 5 | AVL 6 | AVL 7 |
| `MK201` | Mock Deccan Express | `R2` | `MKBL` -> `MKCC` | `08:00` -> `23:45` | `SL` | ₹1,220 (`122000`) | AVL 14 | AVL 15 | AVL 16 | AVL 17 | AVL 18 |
| `MK201` | Mock Deccan Express | `R2` | `MKBL` -> `MKCC` | `08:00` -> `23:45` | `3A` | ₹1,850 (`185000`) | AVL 7 | AVL 8 | AVL 9 | AVL 10 | AVL 11 |
| `MK201` | Mock Deccan Express | `R2` | `MKBL` -> `MKCC` | `08:00` -> `23:45` | `2A` | ₹2,480 (`248000`) | AVL 4 | AVL 5 | AVL 6 | AVL 7 | AVL 8 |
| `MK202` | Mock Coastal Mail | `R2` | `MKCC` -> `MKBL` | `18:30` -> `10:15` | `SL` | ₹1,180 (`118000`) | AVL 20 | AVL 21 | **WL 14 (0)** | AVL 23 | AVL 24 |
| `MK202` | Mock Coastal Mail | `R2` | `MKCC` -> `MKBL` | `18:30` -> `10:15` | `3A` | ₹1,790 (`179000`) | AVL 12 | AVL 13 | **WL 9 (0)** | AVL 15 | AVL 16 |
| `MK202` | Mock Coastal Mail | `R2` | `MKCC` -> `MKBL` | `18:30` -> `10:15` | `2A` | ₹2,420 (`242000`) | AVL 6 | AVL 7 | **WL 4 (0)** | AVL 9 | AVL 10 |
| `MK203` | Mock Charminar SF | `R2` | `MKBL` -> `MKHY` | `20:10` -> `06:40` | `SL` | ₹1,040 (`104000`) | AVL 22 | AVL 23 | AVL 24 | AVL 25 | AVL 26 |
| `MK203` | Mock Charminar SF | `R2` | `MKBL` -> `MKHY` | `20:10` -> `06:40` | `3A` | ₹1,520 (`152000`) | AVL 15 | AVL 16 | AVL 17 | AVL 18 | AVL 19 |
| `MK203` | Mock Charminar SF | `R2` | `MKBL` -> `MKHY` | `20:10` -> `06:40` | `2A` | ₹2,120 (`212000`) | AVL 9 | AVL 10 | AVL 11 | AVL 12 | AVL 13 |
| `MK204` | Mock East Coast SF | `R2` | `MKHY` -> `MKCC` | `11:20` -> `22:50` | `SL` | ₹1,120 (`112000`) | AVL 12 | AVL 13 | AVL 14 | AVL 15 | AVL 16 |
| `MK204` | Mock East Coast SF | `R2` | `MKHY` -> `MKCC` | `11:20` -> `22:50` | `3A` | ₹1,680 (`168000`) | AVL 5 | AVL 6 | AVL 7 | AVL 8 | AVL 9 |
| `MK204` | Mock East Coast SF | `R2` | `MKHY` -> `MKCC` | `11:20` -> `22:50` | `2A` | ₹2,320 (`232000`) | AVL 2 | AVL 3 | AVL 4 | AVL 5 | AVL 6 |

### Existing Bookings

| PNR | Train No | Class | Travel Date | Passenger IDs | Total Fare | Status |
|---|---|---|---|---|---|---|
| `PNR0000001` | `MK103` | `3A` | `2026-11-02` | PAX-001 | ₹1,580 (`158000`) | `confirmed` |
| `PNR0000002` | `MK203` | `SL` | `2026-11-02` | PAX-003, PAX-004 | ₹2,080 (`208000`) | `confirmed` |
