"""Open gas identity shared by molecular references and atmospheric inputs."""


class GasSpecies(str):
    """A nonempty whole-species label, with exact spelling and string-compatible equality.

    Construct an identity from the exact label used by the caller or data source.
    Each reader or model determines which labels it supports. A label alone does
    not establish the applicability of any molecular law or reference.
    """

    def __new__(cls, label: str) -> GasSpecies:
        """Preserve a supplied formula or catalogue label as a shared gas identity.

        Args:
            label: Exact nonempty label from the caller or input boundary.

        Returns:
            A hashable species identity, comparing by its label.

        Raises:
            ValueError: The supplied label is empty.
        """
        if not label:
            raise ValueError("gas species label must be nonempty")
        return super().__new__(cls, label)
