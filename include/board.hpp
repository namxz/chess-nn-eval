#pragma once

#include <array>
#include <string>

#include "bitboard.hpp"
#include "types.hpp"
#include "move.hpp"


class Board {
   public:
    Board();

    void setStartingPosition();
    bool setFen(const std::string& fen);
    std::string toFen() const;

    Bitboard pieces(Colour c) const { return colours_[static_cast<int>(c)]; }
    Bitboard pieces(PieceType pt) const;
    Bitboard pieces(Colour c, PieceType pt) const;
    Bitboard occupied() const { return colours_[0] | colours_[1]; }
    Bitboard empty() const { return ~occupied(); }

    Piece pieceAt(Square s) const { return mailbox_[static_cast<size_t>(s)]; }
    Colour sideToMove() const { return sideToMove_; }
    CastlingRights castlingRights() const { return castling_; }
    Square enPassantSquare() const { return epSquare_; }
    int halfmoveClock() const { return halfmoveClock_; }
    int fullmoveNumber() const { return fullmoveNumber_; }

    void putPiece(Piece p, Square s);
    void removePiece(Square s);
    void makeMove(Move m);
    void flipSideToMove();  // For null move pruning: passes the turn

    
   private:
    std::array<Bitboard, 12> pieces_{};  // Bitboard for each of the 12 piece types
    std::array<Bitboard, 2> colours_{};  // Bitboard for White (0) and Black (1)
    std::array<Piece, 64> mailbox_{};    // Quick square-to-piece lookup array

    Colour sideToMove_{Colour::WHITE};
    CastlingRights castling_{CastlingRights::NONE};
    Square epSquare_{Square::SQ_NONE};
    int halfmoveClock_{0};
    int fullmoveNumber_{1};

    void clear();
};
