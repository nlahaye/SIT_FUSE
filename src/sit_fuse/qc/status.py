"""Status vocabulary shared by the QC modules, the ledger and the stage gates."""
ACCEPTED, RESTRICTED, REJECTED = "accepted", "restricted", "rejected"
GOOD, LOW_INFO, CENSORED, BAD = "good", "low_information", "censored_signal", "bad"
ORDER = {ACCEPTED: 0, RESTRICTED: 1, REJECTED: 2}
CHANNEL_ORDER = {GOOD: 0, LOW_INFO: 1, CENSORED: 1, BAD: 2}


def worst(*statuses):
    """Most severe scene status (accepted < restricted < rejected); unknown values count as restricted."""
    s = [x for x in statuses if x]
    return max(s, key=lambda x: ORDER.get(x, 1)) if s else ACCEPTED
