"""Banco de mentira em memória (compartilhado entre 'sessões' dos testes)."""
STORE: dict[str, dict] = {}
CHAMADAS = {"get": 0, "set": 0, "delete": 0}


class _Snap:
    def __init__(self, d):
        self._d = d
        self.exists = d is not None

    def to_dict(self):
        return dict(self._d) if self._d is not None else None


class FakeDoc:
    def __init__(self, uid, falha=False):
        self.uid, self.falha = uid, falha

    def get(self):
        CHAMADAS["get"] += 1
        if self.falha:
            raise RuntimeError("banco fora do ar")
        return _Snap(STORE.get(self.uid))

    def set(self, dados, merge=False):
        CHAMADAS["set"] += 1
        if self.falha:
            raise RuntimeError("banco fora do ar")
        if not merge:
            STORE[self.uid] = {k: v for k, v in dados.items()}
            return
        atual = STORE.setdefault(self.uid, {})
        for k, v in dados.items():  # merge como no Firestore: mapas se fundem chave a chave
            if isinstance(v, dict) and isinstance(atual.get(k), dict):
                atual[k] = {**atual[k], **v}
            else:
                atual[k] = v

    def delete(self):
        CHAMADAS["delete"] += 1
        if self.falha:
            raise RuntimeError("banco fora do ar")
        STORE.pop(self.uid, None)


def reset():
    STORE.clear()
    for k in CHAMADAS:
        CHAMADAS[k] = 0
